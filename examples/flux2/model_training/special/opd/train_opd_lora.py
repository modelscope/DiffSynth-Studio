from examples.flux2.model_training.train import *
from diffsynth.diffusion import add_opd_config, OPDTrainingMixin, launch_opd_training_task


class OPDTrainingModule(OPDTrainingMixin, Flux2ImageTrainingModule):
    def __init__(
        self,
        teacher_sigmas, teacher_timesteps, teacher_cfg,
        student_sigmas, student_timesteps, student_cfg,
        num_distill_steps=1, min_distill_idx=0, align_at_sigma_zero=False,
        ema_decay=0.0, curriculum_steps=0, stage1_sigmas="", stage1_timesteps="",
        loss_type="mse", huber_c=0.1, fft_weight=0.0, edge_weight=0.0,
        pixel_weight=0.0, pixel_patch_size=24,
        dmd_weight=0.0, dmd_min_sigma=0.05, dmd_max_sigma=0.90, dmd_fake_rank=32,
        default_height=768, default_width=768,
        **kwargs,
    ):
        Flux2ImageTrainingModule.__init__(self, **kwargs)
        self.default_height = default_height
        self.default_width = default_width
        self.init_opd(
            teacher_sigmas=teacher_sigmas, teacher_timesteps=teacher_timesteps, teacher_cfg=teacher_cfg,
            student_sigmas=student_sigmas, student_timesteps=student_timesteps, student_cfg=student_cfg,
            num_distill_steps=num_distill_steps, min_distill_idx=min_distill_idx, align_at_sigma_zero=align_at_sigma_zero,
            ema_decay=ema_decay, curriculum_steps=curriculum_steps,
            stage1_sigmas=stage1_sigmas, stage1_timesteps=stage1_timesteps,
            loss_type=loss_type, huber_c=huber_c, fft_weight=fft_weight, edge_weight=edge_weight,
            pixel_weight=pixel_weight, pixel_patch_size=pixel_patch_size,
            dmd_weight=dmd_weight, dmd_min_sigma=dmd_min_sigma, dmd_max_sigma=dmd_max_sigma, dmd_fake_rank=dmd_fake_rank,
            lora_target_modules=kwargs.get("lora_target_modules", ""), dit_attr_name="dit",
        )

    def get_pipeline_inputs(self, data):
        if data.get("image", None) is not None:
            return super().get_pipeline_inputs(data)
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {"negative_prompt": ""}
        inputs_shared = {
            "input_image": None,
            "height": self.default_height,
            "width": self.default_width,
            "embedded_guidance": 1.0,
            "cfg_scale": 1,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega


if __name__ == "__main__":
    parser = add_opd_config(flux2_parser())
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    args.dataset_base_path, args.dataset_metadata_path = UnifiedDataset.download_if_necessary(
        args.dataset_base_path, args.dataset_metadata_path, args.dataset_id
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(",") if args.data_file_keys else [],
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels, min_pixels=args.min_pixels,
            height=args.height, width=args.width,
            height_division_factor=16, width_division_factor=16,
        ),
    )
    model = OPDTrainingModule(
        teacher_sigmas=args.opd_teacher_sigmas, teacher_timesteps=args.opd_teacher_timesteps, teacher_cfg=args.opd_teacher_cfg,
        student_sigmas=args.opd_student_sigmas, student_timesteps=args.opd_student_timesteps, student_cfg=args.opd_student_cfg,
        num_distill_steps=args.opd_num_distill_steps, min_distill_idx=args.opd_min_distill_idx, align_at_sigma_zero=args.opd_align_at_sigma_zero,
        ema_decay=args.opd_ema_decay, curriculum_steps=args.opd_curriculum_steps,
        stage1_sigmas=args.opd_stage1_sigmas, stage1_timesteps=args.opd_stage1_timesteps,
        loss_type=args.opd_loss_type, huber_c=args.opd_huber_c, fft_weight=args.opd_fft_weight, edge_weight=args.opd_edge_weight,
        pixel_weight=args.opd_pixel_weight, pixel_patch_size=args.opd_pixel_patch_size,
        dmd_weight=args.opd_dmd_weight, dmd_min_sigma=args.opd_dmd_min_sigma, dmd_max_sigma=args.opd_dmd_max_sigma, dmd_fake_rank=args.opd_dmd_fake_rank,
        default_height=args.height or 768, default_width=args.width or 768,
        model_paths=args.model_paths, model_id_with_origin_paths=args.model_id_with_origin_paths,
        extra_model_config_file=args.extra_model_config_file, tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models, lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules, lora_rank=args.lora_rank, lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path, preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing, use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs, fp8_models=args.fp8_models, offload_models=args.offload_models,
        quant_options=args.quant_options, template_model_id_or_path=args.template_model_id_or_path,
        resume_from_checkpoint=args.resume_from_checkpoint, remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_lora_hot_loading=args.enable_lora_hot_loading, task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
    )
    model_logger = ModelLogger(
        args.output_path, remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log, enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project, enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project, enable_csv_log=args.enable_csv_log,
    )
    launch_opd_training_task(accelerator, dataset, model, model_logger, args=args)
