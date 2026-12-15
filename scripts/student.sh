export CUDA_VISIBLE_DEVICES=1

model_name=MTS_31
seq_len=48

python -u run_student.py \
  --task_name long_term_forecast \
  --is_training 0 \
  --kd_type cpcd \
  --kd_loss_weight 0.1 \
  --root_path /you_data_path  \
  --data_path /your_data_file_path \
  --model_id Folsom_$seq_len'_'24 \
  --model $model_name \
  --data Folsom \
  --img_feature_dim 512 \
  --features M \
  --seq_len $seq_len \
  --label_len 0 \
  --pred_len 24 \
  --e_layers 2 \
  --d_layers 3 \
  --factor 3 \
  --enc_in 42 \
  --dec_in 42 \
  --c_out 42 \
  --des 'Exp' \
  --fusion_type similarity \
  --trail tcross \
  --tors student \
  --itr 3
