import torch, os, argparse, accelerate
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import LoadAudioWithTorchaudio, LoadImage, SequencialProcess, ToAbsolutePath
from diffsynth.pipelines.vidu_s3 import AUDIO_SAMPLE_RATE, ViduS3AvatarPipeline, ModelConfig
from diffsynth.diffusion import *
os.environ["TOKENIZERS_PARALLELISM"] = "false"

VIDU_S3_FRAME_RATE = 24
VIDU_S3_TIME_DIVISION_FACTOR = 12
VIDU_S3_TIME_DIVISION_REMAINDER = 1


class ViduS3AvatarTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None, extra_model_config_file=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        enable_grad_on_past_chunks=True,
        silent_on_missing_audio=True,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        quant_options=None,
        resume_from_checkpoint=None, remove_prefix_in_ckpt=None,
        device="cpu",
        task="sft",
    ):
        super().__init__()
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, extra_model_config_file=extra_model_config_file, fp8_models=fp8_models, offload_models=offload_models, quant_options=quant_options, device=device)
        for config in model_configs:
            if "audio_vae" in str(config.origin_file_pattern or config.path):
                config.computation_dtype = torch.float32
        tokenizer_config = ModelConfig(model_id="google/t5gemma-9b-9b-prefixlm-it", origin_file_pattern="./") if tokenizer_path is None else ModelConfig(tokenizer_path)
        self.pipe = ViduS3AvatarPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config)
        self.pipe = self.split_pipeline_units(
            task, self.pipe, trainable_models, lora_base_model,
            remove_unnecessary_params=True,
            force_remove_params_shared=("audio", "enable_grad_on_past_chunks"),
        )
        self.resume_from_checkpoint(resume_from_checkpoint, remove_prefix_in_ckpt)

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.enable_grad_on_past_chunks = enable_grad_on_past_chunks
        self.silent_on_missing_audio = silent_on_missing_audio
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
        }

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_audio":
                if data.get("input_audio") is None:
                    continue
                waveform, sample_rate = data["input_audio"]
                inputs_shared["audio"] = (waveform[..., sample_rate // self.pipe.fps:], sample_rate)
            else:
                inputs_shared[extra_input] = data[extra_input]
        if self.silent_on_missing_audio and "audio" not in inputs_shared:
            inputs_shared["audio"] = (torch.zeros(2, round(inputs_shared["duration"] * AUDIO_SAMPLE_RATE)), AUDIO_SAMPLE_RATE)
        return inputs_shared

    def get_pipeline_inputs(self, data):
        inputs_posi = {}
        inputs_nega = {}
        inputs_shared = {
            "input_video": data["video"],
            "first_frame": data["video"][0],
            "prompts": data["prompts"],
            "time_ranges": data["time_ranges"],
            "duration": (len(data["video"]) - 1) / self.pipe.fps,
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "cfg_scale": 1,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "max_timestep_boundary": 3 / 4,  # The last timestep is only for clean history.
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None:
            inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        inputs[0]["enable_grad_on_past_chunks"] = self.enable_grad_on_past_chunks
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def vidu_s3_avatar_parser():
    parser = argparse.ArgumentParser(description="Vidu-S3 Avatar-Mini single-chunk SFT training.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to the T5Gemma tokenizer.")
    parser.add_argument("--enable_grad_on_past_chunks", default=True, action=argparse.BooleanOptionalAction, help="Backpropagate the target chunk loss through all preceding chunks.")
    parser.add_argument("--silent_on_missing_audio", default=True, action=argparse.BooleanOptionalAction, help="Use silent audio when the training video has no audio track.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    return parser


if __name__ == "__main__":
    parser = vidu_s3_avatar_parser()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    args.dataset_base_path, args.dataset_metadata_path = UnifiedDataset.download_if_necessary(args.dataset_base_path, args.dataset_metadata_path, args.dataset_id)
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            min_pixels=args.min_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=args.num_frames,
            time_division_factor=VIDU_S3_TIME_DIVISION_FACTOR,
            time_division_remainder=VIDU_S3_TIME_DIVISION_REMAINDER,
            frame_rate=VIDU_S3_FRAME_RATE,
            fix_frame_rate=True,
        ),
        special_operator_map={
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudioWithTorchaudio(
                num_frames=args.num_frames,
                time_division_factor=VIDU_S3_TIME_DIVISION_FACTOR,
                time_division_remainder=VIDU_S3_TIME_DIVISION_REMAINDER,
                frame_rate=VIDU_S3_FRAME_RATE,
                fix_frame_rate=True,
            ),
            "references": SequencialProcess(
                SequencialProcess(ToAbsolutePath(args.dataset_base_path) >> LoadImage(convert_RGB=False))
            ),
        },
    )
    model = ViduS3AvatarTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        extra_model_config_file=args.extra_model_config_file,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        enable_grad_on_past_chunks=args.enable_grad_on_past_chunks,
        silent_on_missing_audio=args.silent_on_missing_audio,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        quant_options=args.quant_options,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
    )
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
        enable_csv_log=args.enable_csv_log,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
