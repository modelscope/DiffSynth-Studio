# modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --include "vidu_s3/Vidu-S3-Pose-to-Avatar/*" --local_dir ./data/diffsynth_example_dataset
# modelscope download --model DiffSynth-Studio/Vidu-S3-Pose-to-Avatar --include "models/avatar_training_adapter.safetensors" --local_dir ./models/DiffSynth-Studio/Vidu-S3-Pose-to-Avatar

# Stage 1 (data process)
accelerate launch examples/vidu_s3/model_training/train.py \
  --dataset_base_path "./data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pose-to-Avatar" \
  --dataset_metadata_path "./data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Pose-to-Avatar/metadata.json" \
  --data_file_keys "video,input_audio,context_video" \
  --extra_inputs "input_audio,context_video" \
  --num_frames 121 \
  --max_pixels 262144 \
  --dataset_repeat 1 \
  --model_id_with_origin_paths "GensPI/Vidu-S3:audio_vae/model.safetensors,google/t5gemma-9b-9b-prefixlm-it:model-*.safetensors,facebook/wav2vec2-base-960h:model.safetensors,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --output_path "./models/train/Vidu-S3-Pose-to-Avatar_lora_cache" \
  --lora_base_model "dit" \
  --use_gradient_checkpointing \
  --task "sft:data_process"

# Stage 2 (train)
accelerate launch examples/vidu_s3/model_training/train.py \
  --dataset_base_path "./models/train/Vidu-S3-Pose-to-Avatar_lora_cache" \
  --dataset_repeat 100 \
  --model_id_with_origin_paths "GensPI/Vidu-S3:avatar-mini/backbone/bf16/model-*.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Vidu-S3-Pose-to-Avatar_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "x_qkv,x_proj,a_qkv,a_proj,c_qkv,c_proj,linear_fc1,linear_fc2" \
  --lora_rank 64 \
  --use_gradient_checkpointing \
  --find_unused_parameters \
  --task "sft:train" \
  --save_steps 100 \
  --preset_lora_path "./models/DiffSynth-Studio/Vidu-S3-Pose-to-Avatar/models/avatar_training_adapter.safetensors" \
  --preset_lora_model "dit"