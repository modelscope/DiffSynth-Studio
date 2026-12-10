modelscope download --dataset DiffSynth-Studio/diffsynth_example_dataset --include "ideogram4/Ideogram-4-fp8/*" --local_dir ./data/diffsynth_example_dataset

# Stage 1: cache deterministic preprocessing outputs.
accelerate launch --config_file examples/ideogram4_6/model_training/full/accelerate_config.yaml examples/ideogram4_6/model_training/train.py \
    --learning_rate 1e-4 \
    --num_epochs 5 \
    --lora_rank 32 \
    --use_gradient_checkpointing \
    --find_unused_parameters \
    --dataset_base_path "./data/diffsynth_example_dataset/ideogram4/Ideogram-4-fp8" \
    --dataset_metadata_path "./data/diffsynth_example_dataset/ideogram4/Ideogram-4-fp8/metadata.json" \
    --model_id_with_origin_paths "ideogram-ai/Ideogram-4.6-dev:transformer/diffusion_pytorch_model*.safetensors,ideogram-ai/Ideogram-4.6-dev:text_encoder/model.safetensors,ideogram-ai/Ideogram-4.6-dev:vae/diffusion_pytorch_model.safetensors" \
    --lora_base_model "dit" \
    --remove_prefix_in_ckpt "pipe.dit." \
    --max_pixels 1048576 \
    --dataset_repeat 1 \
    --output_path "./models/train/Ideogram-4.6-dev_split_cache" \
    --lora_target_modules "attention.to_q,attention.to_k,attention.to_v,attention.to_out.0,feed_forward.w1,feed_forward.w2,feed_forward.w3,adaln_modulation" \
    --data_file_keys "image" \
    --offload_models "ideogram-ai/Ideogram-4.6-dev:transformer/diffusion_pytorch_model*.safetensors" \
    --task "sft:data_process"

# Stage 2: train LoRA from the cached dataset.
accelerate launch --config_file examples/ideogram4_6/model_training/full/accelerate_config.yaml examples/ideogram4_6/model_training/train.py \
    --learning_rate 1e-4 \
    --num_epochs 5 \
    --lora_rank 32 \
    --use_gradient_checkpointing \
    --find_unused_parameters \
    --dataset_base_path "./models/train/Ideogram-4.6-dev_split_cache" \
    --model_id_with_origin_paths "ideogram-ai/Ideogram-4.6-dev:transformer/diffusion_pytorch_model*.safetensors,ideogram-ai/Ideogram-4.6-dev:text_encoder/model.safetensors,ideogram-ai/Ideogram-4.6-dev:vae/diffusion_pytorch_model.safetensors" \
    --lora_base_model "dit" \
    --remove_prefix_in_ckpt "pipe.dit." \
    --max_pixels 1048576 \
    --dataset_repeat 100 \
    --output_path "./models/train/Ideogram-4.6-dev_split" \
    --lora_target_modules "attention.to_q,attention.to_k,attention.to_v,attention.to_out.0,feed_forward.w1,feed_forward.w2,feed_forward.w3,adaln_modulation" \
    --data_file_keys "image" \
    --offload_models "ideogram-ai/Ideogram-4.6-dev:text_encoder/model.safetensors,ideogram-ai/Ideogram-4.6-dev:vae/diffusion_pytorch_model.safetensors" \
    --task "sft:train"
