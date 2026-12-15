from data_provider.data_factory import data_provider
from exp.exp_basic_student import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
from utils.kd import inter_causal_kd
warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args, args_img, args_weather):
        self.args_img = args_img
        self.args_weather = args_weather
        self.loss_type = args.loss_type
        super(Exp_Long_Term_Forecast, self).__init__(args)
        self.cpcd = inter_causal_kd(temperature=args.temperature)

    def _load_teacher(self):
        teacher = self.model_dict['MTS_31F'].Model(self.args, self.args_img, self.args_weather)
        state = torch.load(self.args.teacher_checkpoint, map_location='cpu', weights_only=True)
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, 'module.')
        teacher.load_state_dict(state)
        return teacher.to(self.device).requires_grad_(False).eval()

    @torch.no_grad()
    def _teacher_features(self, teacher, x, img_h, img_f, weather_h, weather_f):
        if x.size(0) < 2:
            raise ValueError('CPCD requires at least two examples to swap future observations.')
        # A random cycle has no fixed points. Both modalities use the same donor.
        order = torch.randperm(x.size(0), device=x.device)
        donors = torch.empty_like(order)
        donors[order] = order.roll(1)
        features = teacher(x, img_h, img_f, weather_h, weather_f, future_indices=donors)[-1]
        return features.chunk(2, dim=0)

    def _build_model(self):
        model = self.model_dict[self.args_img.model].Model(self.args, self.args_img, self.args_weather).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):

        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate,
                                 weight_decay=self.args.weight_decay)
        return model_optim

    def _select_criterion(self):
        return nn.MSELoss()
 

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        
        self.model.eval()
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_x_img, batch_y_img, batch_x_weather, batch_y_weather) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_img = batch_x_img.float().to(self.device)
                batch_x_weather = batch_x_weather.float().to(self.device)
                outputs = self.model(batch_x, batch_x_img, None, batch_x_weather, None)[0]
                
                if self.args.data == 'Folsom':
                    f_dim = -42 if self.args.features == 'MS' else 0
                else:
                    f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y_target = batch_y[:, -self.args.pred_len:, f_dim:]

                total_loss.append(criterion(outputs, batch_y_target).item())
                
        avg_total_loss = np.average(total_loss)
        
        self.model.train()
        
        return avg_total_loss, avg_total_loss

    def train(self, setting):
        teacher = self._load_teacher() if self.args.kd_loss_weight > 0 else None
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            
            self.model.train()
            epoch_time = time.time()
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_x_img, batch_y_img, batch_x_weather, batch_y_weather) in enumerate(train_loader):
                iter_count += 1
                
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_img = batch_x_img.float().to(self.device)
                batch_y_img = batch_y_img.float().to(self.device)
                batch_x_weather = batch_x_weather.float().to(self.device)
                batch_y_weather = batch_y_weather.float().to(self.device)
                
                model_optim.zero_grad()
                
                outputs, *_, student_feat = self.model(batch_x, batch_x_img, None, batch_x_weather, None)
                student = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
                loss = criterion(outputs, batch_y[:, -self.args.pred_len:])
                loss = loss + self.args.orth_loss_weight * student.bop_img.get_orthogonality_loss()
                if teacher is not None:
                    matched, perturbed = self._teacher_features(
                        teacher, batch_x, batch_x_img, batch_y_img, batch_x_weather, batch_y_weather)
                    loss = loss + self.args.kd_loss_weight * self.cpcd(student_feat, matched, perturbed)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                model_optim.step()
                
                train_loss.append(loss.item())
                
                if (i + 1) % 100 == 0:
                    print(f"\titers: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}")
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss, vali_ts_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss, test_ts_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            print("Vali Details - TS: {:.7f}".format(vali_ts_loss))
            print("Test Details - TS: {:.7f}".format(test_ts_loss))
            
            early_stopping(vali_loss, self.model, path, model_name='checkpoint.pth')
            
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading models')
            self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, setting, 'checkpoint.pth'),
                                                  map_location=self.device, weights_only=True))

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_x_img, batch_y_img, batch_x_weather, batch_y_weather) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_img = batch_x_img.float().to(self.device)
                batch_x_weather = batch_x_weather.float().to(self.device)

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(batch_x, batch_x_img, None, batch_x_weather, None)[0]
                else:
                    outputs = self.model(batch_x, batch_x_img, None, batch_x_weather, None)[0]

                if self.args.data == 'Folsom':
                    f_dim = -42 if self.args.features == 'MS' else 0
                else:
                    f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, :]

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                outputs = outputs[:, :, f_dim:]
                batch_y = batch_y[:, :, f_dim:]

                pred = outputs
                true = batch_y

                preds.append(pred)
                trues.append(true)

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
      
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation
        if self.args.use_dtw:
            from utils.dtw_metric import accelerated_dtw
            dtw_list = []
            manhattan_distance = lambda x, y: np.abs(x - y)
            for i in range(preds.shape[0]):
                x = preds[i].reshape(-1, 1)
                y = trues[i].reshape(-1, 1)
                if i % 100 == 0:
                    print("calculating dtw iter:", i)
                d, _, _, _ = accelerated_dtw(x, y, dist=manhattan_distance)
                dtw_list.append(d)
            dtw = np.array(dtw_list).mean()
        else:
            dtw = 'Not calculated'
        
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}, dtw:{}'.format(mse, mae, dtw))

        f = open("result_long_term_forecasting_student.txt", 'a')   
        f.write(setting + "  \n")
        f.write("mse:{}, mae:{}".format(mse, mae))
        f.write('\n')
        f.write('\n')
        f.close()

        return
