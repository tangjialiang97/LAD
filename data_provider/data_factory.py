from torch.utils.data import DataLoader


def data_provider(args, flag):
    # Load only the requested dataset. The public release omits some loaders.
    if args.data == 'Folsom':
        from data_provider.data_loader_folsom import SlidingWindowLogicalDailySolarDataset as Data
    elif args.data == 'Water':
        from data_provider.data_loader_water import SlidingWindowWaterDataset as Data
    else:
        from data_provider import data_loader as datasets
        Data = {
            'ETTh1': datasets.Dataset_ETT_hour, 'ETTh2': datasets.Dataset_ETT_hour,
            'ETTm1': datasets.Dataset_ETT_minute, 'ETTm2': datasets.Dataset_ETT_minute,
            'custom': datasets.Dataset_Custom, 'm4': datasets.Dataset_M4,
            'PSM': datasets.PSMSegLoader, 'MSL': datasets.MSLSegLoader,
            'SMAP': datasets.SMAPSegLoader, 'SMD': datasets.SMDSegLoader,
            'SWAT': datasets.SWATSegLoader, 'UEA': datasets.UEAloader,
        }[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1

    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq

    if args.task_name == 'anomaly_detection':
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            win_size=args.seq_len,
            flag=flag,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
    elif args.task_name == 'classification':
        from data_provider.uea import collate_fn
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            flag=flag,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(x, max_len=args.seq_len)
        )
        return data_set, data_loader
    else:
        if args.data == 'm4':
            drop_last = False

        if args.data == 'Folsom':
            if flag == 'test':
                shuffle_flag = False
                drop_last = True

            elif flag == 'valid':
                shuffle_flag = True
                drop_last = True

            else:
                shuffle_flag = True
                drop_last = True

            points_per_hour = 12
            label_len_hours = args.label_len // points_per_hour
            
            data_set = Data(
                root_path=args.root_path,
                data_path=args.data_path,
                flag=flag,
                seq_len_hours=args.seq_len_hours,
                pred_len_hours=args.pred_len_hours,
                label_len_hours=label_len_hours,  # 根据模型的label_len计算
                day_start_time_str="16:00",
                day_end_time_str="00:15",
                stride_minutes=10,
                features=args.features,
                target=args.target,
                scale=True,
                timeenc=0,
                freq='5t'
            )
            print(len(data_set))
            data_loader = DataLoader(
                dataset=data_set,
                batch_size=args.batch_size,
                shuffle=shuffle_flag,
                num_workers=args.num_workers,
                drop_last=drop_last
            )
            return data_set, data_loader
        elif args.data == 'Water':
            data_set = Data(
                root_path=args.root_path,
                data_path=args.data_path,
                flag=flag,
                seq_len=args.seq_len,
                pred_len=args.pred_len,
                label_len=0,
                stride=args.stride,        
                features=args.features,      
                target="target",
                scale=True,
                timeenc=0
                    )
            return data_set, data_loader
        else:
            data_set = Data(
                args = args,
                root_path=args.root_path,
                data_path=args.data_path,
                flag=flag,
                size=[args.seq_len, args.label_len, args.pred_len],
                features=args.features,
                target=args.target,
                timeenc=timeenc,
                freq=freq,
                seasonal_patterns=args.seasonal_patterns
            )
            print(flag, len(data_set))
            data_loader = DataLoader(
                data_set,
                batch_size=batch_size,
                shuffle=shuffle_flag,
                num_workers=args.num_workers,
                drop_last=drop_last)
            return data_set, data_loader
