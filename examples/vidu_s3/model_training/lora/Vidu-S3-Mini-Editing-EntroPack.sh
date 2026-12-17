modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --include "vidu_s3/Vidu-S3-Mini-Editing/*" --local_dir ./data/diffsynth_example_dataset

# Stage 1 (data process)
accelerate launch examples/vidu_s3/model_training/train_editing.py \
  --dataset_base_path "./data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing" \
  --dataset_metadata_path "./data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Editing/metadata.json" \
  --data_file_keys "video,source_video,reference_images" \
  --extra_inputs "reference_images" \
  --num_frames 121 \
  --max_pixels 262144 \
  --dataset_repeat 1 \
  --model_id_with_origin_paths "google/t5gemma-9b-9b-prefixlm-it:model-*.safetensors,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --output_path "./models/train/Vidu-S3-Mini-Editing-EntroPack_lora_cache" \
  --lora_base_model "dit" \
  --use_gradient_checkpointing \
  --task "sft:data_process"

# Stage 2 (train)
accelerate launch examples/vidu_s3/model_training/train_editing.py \
  --dataset_base_path "./models/train/Vidu-S3-Mini-Editing-EntroPack_lora_cache" \
  --dataset_repeat 100 \
  --model_id_with_origin_paths "DiffSynth-Studio/Vidu-S3-EntroPack:models/editing_mini_int8.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Vidu-S3-Mini-Editing-EntroPack_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "x_qkv,x_proj,c_qkv,c_proj,linear_fc1,linear_fc2" \
  --lora_rank 32 \
  --use_gradient_checkpointing \
  --find_unused_parameters \
  --task "sft:train"
