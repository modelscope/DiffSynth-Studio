from contextlib import contextmanager
import math
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import DistributedType
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.tuners_utils import BaseTunerLayer
from diffsynth.core import OffloadTrainingManager
from .logger import ModelLogger
from .runner import (
    exclude_quantized_params_from_ddp_sync,
    get_optimizer_class,
    initialize_deepspeed_gradient_checkpointing,
    launch_data_process_task,
    save_training_args,
)


def move_nested_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: move_nested_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(move_nested_to_cpu(v) for v in obj)
    if isinstance(obj, list):
        return [move_nested_to_cpu(v) for v in obj]
    return obj


def model_fn_opd(pipe, cfg_scale, inputs_shared, inputs_posi, inputs_nega, timestep):
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    return pipe.cfg_guided_model_fn(
        pipe.model_fn, cfg_scale,
        inputs_shared, inputs_posi, inputs_nega,
        **models, timestep=timestep,
    )


def run_trajectory_prepared(
    pipe,
    inputs_shared,
    inputs_posi,
    inputs_nega,
    sigmas,
    timesteps,
    cfg_scale,
    latents=None,
    final_progress_id=None,
    timestep_dtype=None,
):
    shared = dict(inputs_shared)
    shared["cfg_scale"] = cfg_scale
    if latents is not None:
        shared["latents"] = latents
    pipe.scheduler.sigmas, pipe.scheduler.timesteps = sigmas, timesteps

    t_dtype = pipe.torch_dtype if timestep_dtype is None else timestep_dtype
    trajectory = []
    pipe.load_models_to_device(pipe.in_iteration_models)
    noise_pred = None
    for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
        trajectory.append(shared["latents"])
        t = timestep.unsqueeze(0).to(dtype=t_dtype, device=pipe.device)
        noise_pred = model_fn_opd(pipe, cfg_scale, shared, inputs_posi, inputs_nega, t)
        if final_progress_id is not None and progress_id == final_progress_id:
            return trajectory, noise_pred
        shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred, **shared)
    trajectory.append(shared["latents"])
    return trajectory, noise_pred


def _unpack_spatial_latent(x: torch.Tensor, inputs_shared: dict):
    if x.ndim == 4:
        return x
    if x.ndim != 3:
        return None
    b, n, c = x.shape
    h_img = inputs_shared.get("height", None)
    w_img = inputs_shared.get("width", None)
    if h_img and w_img:
        h_lat = int(round(math.sqrt(n * float(h_img) / float(w_img))))
    else:
        h_lat = int(round(math.sqrt(n)))
    if h_lat <= 0 or n % h_lat != 0:
        return None
    w_lat = n // h_lat
    return x.transpose(1, 2).contiguous().view(b, c, h_lat, w_lat)


class OPDTrainingMixin:
    def init_opd(
        self,
        teacher_sigmas,
        teacher_timesteps,
        teacher_cfg,
        student_sigmas,
        student_timesteps,
        student_cfg,
        num_distill_steps=1,
        min_distill_idx=0,
        align_at_sigma_zero=False,
        ema_decay=0.0,
        curriculum_steps=0,
        stage1_sigmas="",
        stage1_timesteps="",
        loss_type="mse",
        huber_c=0.1,
        fft_weight=0.0,
        edge_weight=0.0,
        pixel_weight=0.0,
        pixel_patch_size=24,
        dmd_weight=0.0,
        dmd_min_sigma=0.05,
        dmd_max_sigma=0.90,
        dmd_fake_rank=32,
        lora_target_modules="",
        dit_attr_name="dit",
        timestep_dtype=None,
    ):
        self.teacher_sigmas = self._parse_float_list(teacher_sigmas)
        self.teacher_timesteps = self._parse_float_list(teacher_timesteps)
        self.teacher_cfg = float(teacher_cfg)
        self.student_sigmas = self._parse_float_list(student_sigmas)
        self.student_timesteps = self._parse_float_list(student_timesteps)
        self.student_cfg = float(student_cfg)
        self.num_distill_steps = int(num_distill_steps)
        self.min_distill_idx = int(min_distill_idx)
        self.align_at_sigma_zero = bool(align_at_sigma_zero)

        self.ema_decay = float(ema_decay)
        self.curriculum_steps = int(curriculum_steps)
        self.stage1_sigmas = self._parse_float_list(stage1_sigmas) if stage1_sigmas else None
        self.stage1_timesteps = self._parse_float_list(stage1_timesteps) if stage1_timesteps else None
        self._ema_params = None
        self._curriculum_switched = False

        self.loss_type = str(loss_type).lower()
        self.huber_c = float(huber_c)
        self.fft_weight = float(fft_weight)
        self.edge_weight = float(edge_weight)
        self.pixel_weight = float(pixel_weight)
        self.pixel_patch_size = int(pixel_patch_size)
        self.dmd_weight = float(dmd_weight)
        self.dmd_min_sigma = float(dmd_min_sigma)
        self.dmd_max_sigma = float(dmd_max_sigma)
        self.dmd_fake_rank = int(dmd_fake_rank)
        self._has_fake_adapter = False
        self._fft_weight_cache = {}
        self._vae_frozen = False
        self.dit_attr_name = dit_attr_name
        self.timestep_dtype = timestep_dtype

        if self.dmd_weight > 0.0:
            if not lora_target_modules:
                raise ValueError("Single-backbone dual-LoRA DMD requires `--lora_target_modules`.")
            self._init_fake_score_adapter(lora_target_modules, self.dmd_fake_rank)

    def _init_fake_score_adapter(self, lora_target_modules, fake_rank):
        dit = getattr(self.pipe, self.dit_attr_name)
        ref_param = next(dit.parameters())
        target_modules = self.parse_lora_target_modules(dit, lora_target_modules)
        if isinstance(target_modules, list) and len(target_modules) == 1:
            target_modules = target_modules[0]
        lora_cfg = LoraConfig(r=fake_rank, lora_alpha=fake_rank, target_modules=target_modules)
        dit = inject_adapter_in_model(lora_cfg, dit, adapter_name="fake")
        setattr(self.pipe, self.dit_attr_name, dit)

        for layer in dit.modules():
            if isinstance(layer, BaseTunerLayer):
                layer.set_adapter(["default", "fake"])
        for name, p in dit.named_parameters():
            if (
                ".lora_A.default." in name
                or ".lora_B.default." in name
                or ".lora_A.fake." in name
                or ".lora_B.fake." in name
            ):
                p.data = p.data.to(device=ref_param.device, dtype=self.pipe.torch_dtype)
                p.requires_grad_(True)
        self._has_fake_adapter = True

    @staticmethod
    def _parse_float_list(x):
        if isinstance(x, str):
            x = torch.tensor(list(map(float, x.split(","))))
        return x

    @staticmethod
    def align_sigmas(sigmas, timesteps, target_sigmas, target_timesteps, idx):
        sigma_start = target_sigmas[idx]
        sigma_end = target_sigmas[idx + 1] if idx + 1 < len(target_sigmas) else 0
        aligned_sigmas, aligned_timesteps = [sigma_start], [target_timesteps[idx]]
        for i in range(len(sigmas)):
            if sigmas[i] < sigma_start and sigmas[i] > sigma_end:
                aligned_sigmas.append(sigmas[i])
                aligned_timesteps.append(timesteps[i])
            elif sigmas[i] <= sigma_end:
                break
        return torch.tensor(aligned_sigmas), torch.tensor(aligned_timesteps)

    def switch_model(self, variant="student", active_adapter="default"):
        dit = getattr(self.pipe, self.dit_attr_name)
        for layer in dit.modules():
            if isinstance(layer, BaseTunerLayer):
                for name in list(getattr(layer, "scaling", {}).keys()):
                    if variant == "teacher":
                        layer.set_scale(name, 0.0)
                    elif variant == "student":
                        layer.set_scale(name, 1.0 if name == active_adapter else 0.0)
                    else:
                        layer.set_scale(name, 1.0 if name == variant else 0.0)

    def student_parameters(self):
        return [p for n, p in self.named_parameters() if p.requires_grad and ".fake." not in n]

    def fake_parameters(self):
        if not self._has_fake_adapter:
            return []
        return [p for n, p in self.named_parameters() if p.requires_grad and ".fake." in n]

    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        out = super().export_trainable_state_dict(state_dict, remove_prefix=remove_prefix)
        if self._has_fake_adapter:
            out = {k: v for k, v in out.items() if ".fake." not in k}
        return out

    def update_ema(self, effective_step=0):
        if self.ema_decay <= 0.0:
            return
        if self._ema_params is None:
            self._ema_params = {
                name: p.detach().clone().float()
                for name, p in self.named_parameters()
                if p.requires_grad and ".fake." not in name
            }
            return
        decay = min(self.ema_decay, (1.0 + effective_step) / (10.0 + effective_step))
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name in self._ema_params:
                    ema_p = self._ema_params[name]
                    ema_p.mul_(decay).add_(p.detach().to(device=ema_p.device, dtype=ema_p.dtype), alpha=1.0 - decay)

    def export_ema_state_dict(self, remove_prefix=None):
        if not self._ema_params:
            return None
        state = {
            k: v.to(dtype=self.pipe.torch_dtype, device="cpu").contiguous()
            for k, v in self._ema_params.items()
        }
        if remove_prefix is not None:
            state = {k.removeprefix(remove_prefix): v for k, v in state.items()}
        return state

    @contextmanager
    def _use_ema_for_rollout(self):
        if self.ema_decay <= 0.0 or not self._ema_params:
            yield
            return
        live_backup = {}
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name in self._ema_params:
                    live_backup[name] = p.data.clone()
                    p.data.copy_(self._ema_params[name].to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in self.named_parameters():
                    if name in live_backup:
                        p.data.copy_(live_backup[name])

    def _get_active_student_schedule(self, step=0):
        if self.curriculum_steps > 0 and self.stage1_sigmas is not None and step < self.curriculum_steps:
            return self.stage1_sigmas, self.stage1_timesteps
        if self.curriculum_steps > 0 and self.stage1_sigmas is not None and not self._curriculum_switched:
            self._curriculum_switched = True
            print(
                f"\n[OPD Curriculum] Step {step}: switched from {len(self.stage1_sigmas)}-step stage1 "
                f"to {len(self.student_sigmas)}-step target schedule.",
                flush=True,
            )
        return self.student_sigmas, self.student_timesteps

    def _get_fft_hf_weight(self, h: int, w: int, device: torch.device):
        key = (h, w, device)
        if key not in self._fft_weight_cache:
            fy = torch.fft.fftfreq(h, device=device)[:, None]
            fx = torch.fft.rfftfreq(w, device=device)[None, :]
            r = torch.sqrt(fy * fy + fx * fx) / math.sqrt(0.5)
            weight = r * r
            weight = weight / (weight.mean() + 1e-8)
            self._fft_weight_cache[key] = weight.view(1, 1, h, w // 2 + 1)
        return self._fft_weight_cache[key]

    def _predict_single_step_velocity(self, noisy_x, sigma_val, cfg_scale, inputs_shared, inputs_posi, inputs_nega):
        shared = dict(inputs_shared)
        shared["latents"] = noisy_x.to(dtype=self.pipe.torch_dtype)
        shared["cfg_scale"] = cfg_scale
        self.pipe.load_models_to_device(self.pipe.in_iteration_models)
        t_dtype = self.pipe.torch_dtype if self.timestep_dtype is None else self.timestep_dtype
        t = torch.tensor([sigma_val * 1000.0], dtype=t_dtype, device=self.pipe.device)
        return model_fn_opd(self.pipe, cfg_scale, shared, inputs_posi, inputs_nega, t).float()

    def _compute_fake_score_loss(self, clean_sample, inputs_shared, inputs_posi, inputs_nega):
        clean_det = clean_sample.detach().float()
        sigma_val = float(torch.empty(1).uniform_(0.02, 0.98).item())
        eps = torch.randn_like(clean_det)
        noisy = (1.0 - sigma_val) * clean_det + sigma_val * eps
        self.switch_model("fake")
        v_fake = self._predict_single_step_velocity(noisy, sigma_val, 1.0, inputs_shared, inputs_posi, inputs_nega)
        return F.mse_loss(v_fake, eps - clean_det)

    def _compute_dmd_loss(self, x0_student, inputs_shared, inputs_posi, inputs_nega):
        x0_det = x0_student.detach().float()
        sigma_val = float(torch.empty(1).uniform_(self.dmd_min_sigma, self.dmd_max_sigma).item())
        eps = torch.randn_like(x0_det)
        noisy = (1.0 - sigma_val) * x0_det + sigma_val * eps

        with torch.no_grad():
            self.switch_model("teacher")
            v_real = self._predict_single_step_velocity(noisy, sigma_val, self.teacher_cfg, inputs_shared, inputs_posi, inputs_nega)
            mu_real = noisy - sigma_val * v_real

            self.switch_model("fake")
            v_fake = self._predict_single_step_velocity(noisy, sigma_val, 1.0, inputs_shared, inputs_posi, inputs_nega)
            mu_fake = noisy - sigma_val * v_fake

            dims = tuple(range(1, x0_det.ndim))
            scale = (x0_det - mu_real).abs().mean(dim=dims, keepdim=True).clamp_min(1e-5)
            direction = torch.nan_to_num((mu_fake - mu_real) / scale).clamp(-10.0, 10.0)

        self.switch_model("student")
        return 0.5 * F.mse_loss(x0_student.float(), (x0_det - direction).detach())

    def _compute_pixel_patch_loss(self, x0_s: torch.Tensor, x0_t: torch.Tensor):
        vae = getattr(self.pipe, "vae", None)
        if vae is None:
            return x0_s.new_tensor(0.0)
        if not self._vae_frozen:
            vae.requires_grad_(False)
            vae.eval()
            self._vae_frozen = True

        vae_param = next(vae.parameters())
        if vae_param.device != x0_s.device:
            vae.to(x0_s.device)

        _, _, h_lat, w_lat = x0_s.shape
        ph = min(h_lat, self.pixel_patch_size)
        pw = min(w_lat, self.pixel_patch_size)
        y0 = int(torch.randint(0, h_lat - ph + 1, (1,)).item()) if h_lat > ph else 0
        x0 = int(torch.randint(0, w_lat - pw + 1, (1,)).item()) if w_lat > pw else 0

        p_s = x0_s[:, :, y0:y0 + ph, x0:x0 + pw].to(dtype=vae_param.dtype)
        p_t = x0_t[:, :, y0:y0 + ph, x0:x0 + pw].detach().to(dtype=vae_param.dtype)

        with torch.no_grad():
            rgb_t = vae.decode(p_t).float()
        rgb_s = vae.decode(p_s).float()

        diff = rgb_s - rgb_t
        charb = torch.sqrt(diff * diff + 1e-4).mean()
        gx_diff = (rgb_s[..., :, 1:] - rgb_s[..., :, :-1]) - (rgb_t[..., :, 1:] - rgb_t[..., :, :-1])
        gy_diff = (rgb_s[..., 1:, :] - rgb_s[..., :-1, :]) - (rgb_t[..., 1:, :] - rgb_t[..., :-1, :])
        edge = 0.5 * (torch.sqrt(gx_diff * gx_diff + 1e-4).mean() + torch.sqrt(gy_diff * gy_diff + 1e-4).mean())
        fft_diff = torch.fft.rfft2(rgb_s, norm="ortho") - torch.fft.rfft2(rgb_t, norm="ortho")
        hf_w = self._get_fft_hf_weight(rgb_s.shape[-2], rgb_s.shape[-1], rgb_s.device)
        fft_loss = (hf_w * torch.sqrt(fft_diff.real ** 2 + fft_diff.imag ** 2 + 1e-6)).mean()
        return charb + 1.5 * edge + 0.5 * fft_loss

    def prepare_opd_inputs(self, data):
        inputs_shared, inputs_posi, inputs_nega = self.get_pipeline_inputs(data)
        inputs_shared["input_image"] = None
        inputs_shared["cfg_scale"] = max(self.teacher_cfg, self.student_cfg)
        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(
                unit, self.pipe, inputs_shared, inputs_posi, inputs_nega
            )
        return inputs_shared, inputs_posi, inputs_nega

    def prepare_batch_and_rollout(self, data, inputs=None, step=0):
        active_sigmas, active_timesteps = self._get_active_student_schedule(step)
        if self.task == "opd:train":
            raw = inputs if inputs is not None else data
            inputs_shared, inputs_posi, inputs_nega = self.transfer_data_to_device(
                raw, self.pipe.device, self.pipe.torch_dtype
            )
            inputs_shared = dict(inputs_shared)
            inputs_shared["use_gradient_checkpointing"] = self.use_gradient_checkpointing
            inputs_shared["use_gradient_checkpointing_offload"] = self.use_gradient_checkpointing_offload
            fresh_noise = torch.randn_like(inputs_shared["latents"])
            inputs_shared["latents"] = fresh_noise
            if "noise" in inputs_shared:
                inputs_shared["noise"] = fresh_noise
        else:
            with torch.no_grad():
                inputs_shared, inputs_posi, inputs_nega = self.prepare_opd_inputs(data)

        self.switch_model("student")
        with self._use_ema_for_rollout():
            with torch.no_grad():
                trajectory, _ = run_trajectory_prepared(
                    self.pipe, inputs_shared, inputs_posi, inputs_nega,
                    active_sigmas, active_timesteps, self.student_cfg,
                    timestep_dtype=self.timestep_dtype,
                )
        return (inputs_shared, inputs_posi, inputs_nega), trajectory

    def compute_opd_loss(
        self,
        student_output,
        teacher_output,
        latents,
        sigma_start,
        target_sigma,
        inputs_shared,
        inputs_posi=None,
        inputs_nega=None,
    ):
        s_f = student_output.float()
        t_f = teacher_output.float()
        diff = s_f - t_f

        if self.loss_type == "huber":
            c = self.huber_c
            loss = (torch.sqrt(diff * diff + c * c) - c).mean()
        else:
            loss = (diff * diff).mean()

        t_sig = float(target_sigma.item()) if isinstance(target_sigma, torch.Tensor) else float(target_sigma)
        need_pixel = self.pixel_weight > 0.0 and t_sig == 0.0
        need_dmd = self._has_fake_adapter and self.dmd_weight > 0.0 and t_sig == 0.0

        if self.fft_weight > 0.0 or self.edge_weight > 0.0 or need_pixel or need_dmd:
            sig = float(sigma_start.item()) if isinstance(sigma_start, torch.Tensor) else float(sigma_start)
            x0_s_raw = latents.float() - sig * s_f
            x0_t_raw = latents.float() - sig * t_f
            x0_s = _unpack_spatial_latent(x0_s_raw, inputs_shared)
            x0_t = _unpack_spatial_latent(x0_t_raw, inputs_shared)
            if x0_s is not None and x0_t is not None:
                if self.fft_weight > 0.0:
                    fft_diff = torch.fft.rfft2(x0_s, norm="ortho") - torch.fft.rfft2(x0_t, norm="ortho")
                    hf_w = self._get_fft_hf_weight(x0_s.shape[-2], x0_s.shape[-1], x0_s.device)
                    fft_loss = (hf_w * torch.sqrt(fft_diff.real ** 2 + fft_diff.imag ** 2 + 1e-6)).mean()
                    loss = loss + self.fft_weight * fft_loss
                if self.edge_weight > 0.0:
                    dx_diff = (x0_s[..., :, 1:] - x0_s[..., :, :-1]) - (x0_t[..., :, 1:] - x0_t[..., :, :-1])
                    dy_diff = (x0_s[..., 1:, :] - x0_s[..., :-1, :]) - (x0_t[..., 1:, :] - x0_t[..., :-1, :])
                    eps = 0.05
                    edge_loss = 0.5 * (
                        (torch.sqrt(dx_diff * dx_diff + eps * eps) - eps).mean()
                        + (torch.sqrt(dy_diff * dy_diff + eps * eps) - eps).mean()
                    )
                    loss = loss + self.edge_weight * edge_loss
                if need_pixel:
                    loss = loss + self.pixel_weight * self._compute_pixel_patch_loss(x0_s, x0_t)
            if need_dmd:
                loss = loss + self.dmd_weight * self._compute_dmd_loss(x0_s_raw, inputs_shared, inputs_posi, inputs_nega)
        return loss

    def forward_fake_phase(self, prepared, trajectory):
        inputs_shared, inputs_posi, inputs_nega = prepared
        return self._compute_fake_score_loss(trajectory[-1], inputs_shared, inputs_posi, inputs_nega)

    def forward_student_phase(self, prepared, trajectory, step=0):
        inputs_shared, inputs_posi, inputs_nega = prepared
        active_sigmas, active_timesteps = self._get_active_student_schedule(step)
        loss = 0
        distill_idx = torch.randperm(len(active_sigmas) - self.min_distill_idx) + self.min_distill_idx
        for idx in distill_idx[:self.num_distill_steps].tolist():
            aligned_sigmas, aligned_timesteps = self.align_sigmas(
                self.teacher_sigmas, self.teacher_timesteps,
                active_sigmas, active_timesteps, idx,
            )
            latents = trajectory[idx]

            self.switch_model("teacher")
            with torch.no_grad():
                teacher_trajectory, last_model_output = run_trajectory_prepared(
                    self.pipe, inputs_shared, inputs_posi, inputs_nega,
                    aligned_sigmas, aligned_timesteps, self.teacher_cfg,
                    latents=latents, timestep_dtype=self.timestep_dtype,
                )
            sigma_end = active_sigmas[idx + 1] if idx + 1 < len(active_sigmas) else 0
            target_sigma = 0 if self.align_at_sigma_zero else sigma_end
            teacher_output = (
                teacher_trajectory[-1] + target_sigma * last_model_output - latents
            ) / (target_sigma - aligned_sigmas[0])

            self.switch_model("student")
            _, student_output = run_trajectory_prepared(
                self.pipe, inputs_shared, inputs_posi, inputs_nega,
                aligned_sigmas, aligned_timesteps, self.student_cfg,
                latents=latents, final_progress_id=0, timestep_dtype=self.timestep_dtype,
            )

            loss = loss + self.compute_opd_loss(
                student_output, teacher_output, latents, aligned_sigmas[0], target_sigma,
                inputs_shared, inputs_posi, inputs_nega,
            )
        self.switch_model("student")
        return loss

    def forward(self, data, inputs=None, phase=None, prepared=None, trajectory=None, step=0):
        if self.task == "opd:data_process":
            with torch.no_grad():
                out = self.prepare_opd_inputs(data)
            return move_nested_to_cpu(out)

        if phase == "fake":
            return self.forward_fake_phase(prepared, trajectory)
        if phase == "student":
            return self.forward_student_phase(prepared, trajectory, step=step)

        prepared, trajectory = self.prepare_batch_and_rollout(data, inputs=inputs, step=step)
        return self.forward_student_phase(prepared, trajectory, step=step)


def launch_opd_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: torch.nn.Module,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    enable_model_cpu_offload: bool = False,
    enable_optimizer_cpu_offload: bool = False,
    cpu_offload_split_threshold: int = None,
    customized_optimizer: str = None,
    warm_up_steps: int = 5,
    dmd_warmup_steps: int = 0,
    dmd_fake_updates_per_student: int = 1,
    dmd_fake_learning_rate: float = None,
    args=None,
    **kwargs,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        customized_optimizer = args.customized_optimizer
        warm_up_steps = getattr(args, "warm_up_steps", warm_up_steps)
        dmd_warmup_steps = getattr(args, "opd_dmd_warmup_steps", dmd_warmup_steps)
        dmd_fake_updates_per_student = getattr(args, "opd_dmd_fake_updates_per_student", dmd_fake_updates_per_student)
        dmd_fake_learning_rate = getattr(args, "opd_dmd_fake_learning_rate", dmd_fake_learning_rate)

    if getattr(model, "task", "") == "opd:data_process":
        return launch_data_process_task(accelerator, dataset, model, model_logger, num_workers=num_workers, args=args)

    use_dmd = bool(getattr(model, "_has_fake_adapter", False))
    if use_dmd:
        if accelerator.distributed_type == DistributedType.DEEPSPEED:
            raise ValueError("OPD+DMD dual-LoRA training does not support DeepSpeed.")
        if enable_model_cpu_offload:
            raise ValueError("OPD+DMD dual-LoRA training does not support model CPU offload.")
        if dmd_fake_updates_per_student < 1:
            raise ValueError("`opd_dmd_fake_updates_per_student` must be >= 1.")
        if dmd_warmup_steps < 0:
            raise ValueError("`opd_dmd_warmup_steps` must be >= 0.")

    if accelerator.is_main_process:
        save_training_args(args)

    optimizer_class = get_optimizer_class(customized_optimizer)
    student_params = model.student_parameters()
    student_optimizer = optimizer_class(student_params, lr=learning_rate, weight_decay=weight_decay)
    student_scheduler = torch.optim.lr_scheduler.LambdaLR(
        student_optimizer, lambda s: min(1.0, (s + 1) / max(1, warm_up_steps))
    )

    fake_optimizer = fake_scheduler = None
    if use_dmd:
        fake_lr = learning_rate if dmd_fake_learning_rate is None else dmd_fake_learning_rate
        fake_params = model.fake_parameters()
        fake_optimizer = optimizer_class(fake_params, lr=fake_lr, weight_decay=weight_decay)
        fake_scheduler = torch.optim.lr_scheduler.LambdaLR(
            fake_optimizer, lambda s: min(1.0, (s + 1) / max(1, warm_up_steps))
        )

    dataloader = torch.utils.data.DataLoader(
        dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers
    )

    if enable_model_cpu_offload:
        student_optimizer, dataloader = accelerator.prepare(student_optimizer, dataloader)
        model.pipe.device = accelerator.device
        offload_manager = OffloadTrainingManager(
            model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold
        )
    else:
        model.to(device=accelerator.device)
        exclude_quantized_params_from_ddp_sync(accelerator, model)
        if use_dmd:
            model, student_optimizer, fake_optimizer, dataloader = accelerator.prepare(
                model, student_optimizer, fake_optimizer, dataloader
            )
        else:
            model, student_optimizer, dataloader = accelerator.prepare(model, student_optimizer, dataloader)

    initialize_deepspeed_gradient_checkpointing(accelerator)
    unwrapped = accelerator.unwrap_model(model)

    def _save_ema(file_name):
        if unwrapped.ema_decay <= 0.0:
            return
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            ema_state = unwrapped.export_ema_state_dict(remove_prefix=model_logger.remove_prefix_in_ckpt)
            if ema_state:
                ema_state = model_logger.state_dict_converter(ema_state)
                os.makedirs(model_logger.output_path, exist_ok=True)
                path = os.path.join(model_logger.output_path, file_name)
                accelerator.save(ema_state, path, safe_serialization=True)

    student_updates = 0
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader, disable=not accelerator.is_main_process):
            step = model_logger.num_steps
            update_student = (
                (not use_dmd)
                or (step >= dmd_warmup_steps and (step - dmd_warmup_steps) % dmd_fake_updates_per_student == 0)
            )
            with accelerator.accumulate(model):
                if getattr(dataset, "load_from_cache", False):
                    prepared, trajectory = unwrapped.prepare_batch_and_rollout({}, inputs=data, step=step)
                else:
                    prepared, trajectory = unwrapped.prepare_batch_and_rollout(data, inputs=None, step=step)

                loss_for_log = None
                if use_dmd:
                    loss_fake = model({}, phase="fake", prepared=prepared, trajectory=trajectory)
                    accelerator.backward(loss_fake)
                    loss_for_log = loss_fake.detach()

                if update_student:
                    loss_student = model({}, phase="student", prepared=prepared, trajectory=trajectory, step=step)
                    accelerator.backward(loss_student)
                    if enable_model_cpu_offload:
                        offload_manager.after_backward()
                    loss_for_log = loss_student.detach()

                if accelerator.sync_gradients:
                    if use_dmd:
                        fake_optimizer.step()
                        if not getattr(fake_optimizer, "step_was_skipped", False):
                            fake_scheduler.step()
                        fake_optimizer.zero_grad(set_to_none=True)

                    if update_student:
                        student_optimizer.step()
                        if not getattr(student_optimizer, "step_was_skipped", False):
                            student_scheduler.step()
                            unwrapped.update_ema(effective_step=student_updates)
                            student_updates += 1
                        student_optimizer.zero_grad(set_to_none=True)

                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss_for_log)
                    if save_steps is not None and model_logger.num_steps % save_steps == 0:
                        _save_ema(f"step-{model_logger.num_steps}-ema.safetensors")

        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
            _save_ema(f"epoch-{epoch_id}-ema.safetensors")

    prev_steps = model_logger.num_steps
    model_logger.on_training_end(accelerator, model, save_steps)
    if save_steps is not None and prev_steps % save_steps != 0:
        _save_ema(f"step-{prev_steps}-ema.safetensors")
