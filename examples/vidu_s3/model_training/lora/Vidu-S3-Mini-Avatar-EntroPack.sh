modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --include "vidu_s3/Vidu-S3-Mini-Avatar/*" --local_dir ./data/diffsynth_example_dataset

# Stage 1 (data process)
accelerate launch examples/vidu_s3/model_training/train.py \
  --dataset_base_path "./data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar" \
  --dataset_metadata_path "./data/diffsynth_example_dataset/vidu_s3/Vidu-S3-Mini-Avatar/metadata.json" \
  --data_file_keys "video,input_audio" \
  --extra_inputs "input_audio" \
  --num_frames 121 \
  --max_pixels 262144 \
  --dataset_repeat 1 \
  --model_id_with_origin_paths "GensPI/Vidu-S3:audio_vae/model.safetensors,google/t5gemma-9b-9b-prefixlm-it:model-*.safetensors,facebook/wav2vec2-base-960h:model.safetensors,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth" \
  --output_path "./models/train/Vidu-S3-Mini-Avatar-EntroPack_lora_cache" \
  --lora_base_model "dit" \
  --use_gradient_checkpointing \
  --task "sft:data_process"

# Stage 2 (train)
# For the 4/5 bpp backbone, use DiffSynth-Studio/Vidu-S3-EntroPack:models/avatar_mini_int8_4bpp_5bpp.safetensors instead.
accelerate launch examples/vidu_s3/model_training/train.py \
  --dataset_base_path "./models/train/Vidu-S3-Mini-Avatar-EntroPack_lora_cache" \
  --dataset_repeat 100 \
  --model_id_with_origin_paths "DiffSynth-Studio/Vidu-S3-EntroPack:models/avatar_mini_int8_6.5bpp.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Vidu-S3-Mini-Avatar-EntroPack_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "x_qkv,x_proj,a_qkv,a_proj,c_qkv,c_proj,linear_fc1,linear_fc2" \
  --lora_rank 32 \
  --use_gradient_checkpointing \
  --find_unused_parameters \
  --task "sft:train"
