import os, torch, accelerate, argparse
from diffsynth.core import UnifiedDataset
from diffsynth.diffusion import ModelLogger, add_general_config, add_image_size_config, add_dmd2_config
from diffsynth.diffusion.dmd2 import DMD2TrainingModule, launch_dmd2_training_task
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class Flux2DMD2TrainingModule(DMD2TrainingModule):
    def __init__(
        self,
        student_sigmas, student_timesteps, teacher_cfg=4.,
        min_timestep_dmd=20, max_timestep_dmd=981,
        model_paths=None, model_id_with_origin_paths=None, extra_model_config_file=None, tokenizer_path=None, quant_options=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=128, lora_dtype=None, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gan=True, generator_gan_loss_weight=0.005, discriminator_gan_loss_weight=0.01,
        classifier_channels=1280, feature_module_of_dit_for_gan="single_transformer_blocks.7",
        use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False,
        extra_inputs=None, device="cpu",
        noise_sampling="uniform",
    ):
        super().__init__()

        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, extra_model_config_file=extra_model_config_file, quant_options=quant_options, device=device)
        tokenizer_config = self.parse_path_or_model_id(tokenizer_path, default_value=ModelConfig(model_id="black-forest-labs/FLUX.2-dev", origin_file_pattern="tokenizer/"))
        self.pipe = Flux2ImagePipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config)
        if use_gan and self.pipe.vae is None:
            raise ValueError("FLUX.2 GAN training requires VAE weights.")

        # Training mode
        self.switch_pipe_to_dmd2_training_mode(
            self.pipe,
            student_sigmas, student_timesteps, teacher_cfg,
            min_timestep_dmd, max_timestep_dmd,
            lora_base_model, lora_target_modules, lora_rank, lora_dtype, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            use_gan, generator_gan_loss_weight, discriminator_gan_loss_weight,
            classifier_channels, feature_module_of_dit_for_gan,
            trainable_models,
            noise_sampling=noise_sampling,
        )

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []

    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {"negative_prompt": ""}
        inputs_shared = {
            "input_image": data["image"],
            "height": data["image"].size[1],
            "width": data["image"].size[0],
            "embedded_guidance": 1.0,
            "cfg_scale": 1,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def prepare_batch(self, data):
        inputs_shared, inputs_posi, inputs_nega = self.get_pipeline_inputs(data)
        inputs_shared["cfg_scale"] = self.teacher_cfg
        if not self.gan:
            inputs_shared["input_image"] = None
        inputs = self.transfer_data_to_device((inputs_shared, inputs_posi, inputs_nega), self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        return inputs

    @property
    def gan_feature_channels(self):
        return self.pipe.dit.inner_dim

    def reshape_gan_features(self, features, inputs_shared):
        height, width = inputs_shared["height"] // 16, inputs_shared["width"] // 16
        # Double blocks return (text, image); single blocks concatenate text before image.
        features = features[1] if isinstance(features, tuple) else features[:, -height * width:]
        return features.transpose(1, 2).reshape(features.shape[0], -1, height, width)


def flux2_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_image_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    return parser


if __name__ == "__main__":
    parser = add_dmd2_config(flux2_parser())
    parser.set_defaults(dmd2_teacher_cfg=4., dmd2_feature_module_of_dit_for_gan="single_transformer_blocks.7")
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
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            min_pixels=args.min_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
        ),
    )
    model = Flux2DMD2TrainingModule(
        student_sigmas=args.dmd2_student_sigmas,
        student_timesteps=args.dmd2_student_timesteps,
        use_gan=args.dmd2_gan,
        generator_gan_loss_weight=args.dmd2_generator_gan_loss_weight,
        discriminator_gan_loss_weight=args.dmd2_discriminator_gan_loss_weight,
        classifier_channels=args.dmd2_classifier_channels,
        feature_module_of_dit_for_gan=args.dmd2_feature_module_of_dit_for_gan,
        teacher_cfg=args.dmd2_teacher_cfg,
        min_timestep_dmd=args.dmd2_min_timestep,
        max_timestep_dmd=args.dmd2_max_timestep,
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        extra_model_config_file=args.extra_model_config_file,
        tokenizer_path=args.tokenizer_path,
        quant_options=args.quant_options,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_dtype=args.dmd2_lora_dtype,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        noise_sampling=args.dmd2_noise_sampling,
        device=accelerator.device,
    )
    model.resume_from_checkpoint(args.resume_from_checkpoint, args.remove_prefix_in_ckpt)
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
    launch_dmd2_training_task(accelerator, dataset, model, model_logger, args=args)
