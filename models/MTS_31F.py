import torch
import torch.nn as nn
from models.encoder import Model as encoder
from models.encoder_img import Model as encoder_img
from models.utils import BilinearOrthogonalProjector as bop
from models.fusion import cal_similarity


class Model(nn.Module):
    def __init__(self, args, args_img, args_weather):
        super(Model, self).__init__()
        self.args = args
        self.args_img = args_img
        self.branch_ts = encoder(args)
        self.branch_img = encoder_img(args_img)
        self.branch_weather = encoder_img(args_weather)
        self.bop_img = bop(args_img.H, args_img.W, args_img.r_h, args_img.r_w)
        
        # Project image and weather features to time series feature dimension separately
        self.img_projection = nn.Linear(args_img.c_out, args.c_out)  # 512 -> 42
        self.weather_projection = nn.Linear(args_weather.c_out, args.c_out)  # 6 -> 42
        
        # Learnable fusion weights
        self.fusion_weights = nn.Parameter(torch.tensor([1.0, 1.0, 1.0]))  # [time_series, image, weather]
        
    def forward(self, x_ts, x_img_h, x_img_f, x_weather_h, x_weather_f, ab=None, future_indices=None):
        # Process time series features
        x_ts_f_pred = self.branch_ts(x_ts)
        # Some loaders prepend a historical label window to each future stream.
        x_img_f = x_img_f[:, -self.args.pred_len:]
        x_weather_f = x_weather_f[:, -self.args.pred_len:]

        # CPCD pairs share the target prediction and all historical inputs.
        if future_indices is not None:
            x_ts_f_pred = torch.cat((x_ts_f_pred, x_ts_f_pred))
            x_img_h = torch.cat((x_img_h, x_img_h))
            x_weather_h = torch.cat((x_weather_h, x_weather_h))
            x_img_f = torch.cat((x_img_f, x_img_f[future_indices]))
            x_weather_f = torch.cat((x_weather_f, x_weather_f[future_indices]))

        # Concatenate x_img_h and x_img_f
        x_img = torch.cat([x_img_h, x_img_f], dim=1)
        x_weather = torch.cat([x_weather_h, x_weather_f], dim=1)
        
        # Process image sequences of different lengths separately with complete parameters
        x_img_f_pred = self.branch_img(self.bop_img(x_img) if x_img.ndim == 4 else x_img)
        x_img_f_pred = self.img_projection(x_img_f_pred)
        x_weather_f_pred = self.branch_weather(x_weather)
        x_weather_f_pred = self.weather_projection(x_weather_f_pred)
    
        # Calculate similarity and expand to sequence length dimension
        sim_img_ts = cal_similarity(x_img_f_pred, x_ts_f_pred)  # (batch_size, 1, feature_dim)
        sim_weather_ts = cal_similarity(x_weather_f_pred, x_ts_f_pred)  # (batch_size, 1, feature_dim)
        
        x_fused = x_ts_f_pred + x_img_f_pred * sim_img_ts + x_weather_f_pred * sim_weather_ts
                
        # Feature processing after fusion
        feat = x_fused.clone()
        return x_fused, sim_img_ts, sim_weather_ts, feat
