import torch, math
import numpy as np
from typing_extensions import Literal


class FlowMatchScheduler():

    def __init__(self, template: Literal["FLUX.1", "Wan", "Qwen-Image", "FLUX.2", "FLUX.3", "Z-Image", "LTX-2", "Qwen-Image-Lightning", "ERNIE-Image", "MOSS-Image", "ACE-Step", "Ideogram4", "Ideogram4.6", "Krea-2", "Boogu", "MiniMax-H3", "MiniMax-H3-Pi", "MiniMax-H3-Image", "MiniMax-Music3", "LingBot-Video", "SenseNova-U1", "YuE2", "Fibo", "HiUni", "Ming-Image", "MAGI-2-preview", "MAGI-2", "Vidu-S3", "ACE-Music"] = "FLUX.1"):
        self.set_timesteps_fn = {
            "FLUX.1": FlowMatchScheduler.set_timesteps_flux,
            "Wan": FlowMatchScheduler.set_timesteps_wan,
            "Qwen-Image": FlowMatchScheduler.set_timesteps_qwen_image,
            "FLUX.2": FlowMatchScheduler.set_timesteps_flux2,
            "FLUX.3": FlowMatchScheduler.set_timesteps_flux3,
            "Z-Image": FlowMatchScheduler.set_timesteps_z_image,
            "LTX-2": FlowMatchScheduler.set_timesteps_ltx2,
            "Qwen-Image-Lightning": FlowMatchScheduler.set_timesteps_qwen_image_lightning,
            "ERNIE-Image": FlowMatchScheduler.set_timesteps_ernie_image,
            "MOSS-Image": FlowMatchScheduler.set_timesteps_moss_image,
            "ACE-Step": FlowMatchScheduler.set_timesteps_ace_step,
            "HiDream-O1-Image": FlowMatchScheduler.set_timesteps_hidream_o1_image,
            "Ideogram4": FlowMatchScheduler.set_timesteps_ideogram4,
            "Ideogram4.6": FlowMatchScheduler.set_timesteps_ideogram4_6,
            "Krea-2": FlowMatchScheduler.set_timesteps_krea2,
            "Boogu": FlowMatchScheduler.set_timesteps_boogu,
            "MiniMax-H3": FlowMatchScheduler.set_timesteps_minimax_h3,
            "MiniMax-H3-Image": FlowMatchScheduler.set_timesteps_minimax_h3_image,
            "MiniMax-H3-Pi": FlowMatchScheduler.set_timesteps_minimax_h3_pi,
            "MiniMax-Music3": FlowMatchScheduler.set_timesteps_minimax_music3,
            "LingBot-Video": FlowMatchScheduler.set_timesteps_lingbot_video,
            "SenseNova-U1": FlowMatchScheduler.set_timesteps_sensenova_u1,
            "YuE2": FlowMatchScheduler.set_timesteps_yue2,
            "Fibo": FlowMatchScheduler.set_timesteps_fibo,
            "HiUni": FlowMatchScheduler.set_timesteps_hiuni,
            "Ming-Image": FlowMatchScheduler.set_timesteps_ming_image,
            "MAGI-2-preview": FlowMatchScheduler.set_timesteps_magi2_preview,
            "MAGI-2": FlowMatchScheduler.set_timesteps_magi2,
            "Vidu-S3": FlowMatchScheduler.set_timesteps_vidu_s3,
            "ACE-Music": FlowMatchScheduler.set_timesteps_ace_music,
        }.get(template, FlowMatchScheduler.set_timesteps_flux)
        self.num_train_timesteps = 1000

    @staticmethod
    def set_timesteps_flux(num_inference_steps=100, denoising_strength=1.0, shift=None, sigma_min=None):
        sigma_min = 0.003/1.002 if sigma_min is None else sigma_min
        sigma_max = 1.0
        shift = 3 if shift is None else shift
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps)
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps
    
    @staticmethod
    def set_timesteps_wan(num_inference_steps=100, denoising_strength=1.0, shift=None):
        sigma_min = 0.0
        sigma_max = 1.0
        shift = 5 if shift is None else shift
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps
    
    @staticmethod
    def _calculate_shift_qwen_image(image_seq_len, base_seq_len=256, max_seq_len=8192, base_shift=0.5, max_shift=0.9):
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        mu = image_seq_len * m + b
        return mu
    
    @staticmethod
    def set_timesteps_qwen_image(num_inference_steps=100, denoising_strength=1.0, exponential_shift_mu=None, dynamic_shift_len=None, sigmas=None):
        sigma_min = 0.0
        sigma_max = 1.0
        num_train_timesteps = 1000
        shift_terminal = 0.02
        # Sigmas
        if sigmas is None:
            sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
            sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
            # Mu
            if exponential_shift_mu is not None:
                mu = exponential_shift_mu
            elif dynamic_shift_len is not None:
                mu = FlowMatchScheduler._calculate_shift_qwen_image(dynamic_shift_len)
            else:
                mu = 0.8
            sigmas = math.exp(mu) / (math.exp(mu) + (1 / sigmas - 1))
            # Shift terminal
            one_minus_z = 1 - sigmas
            scale_factor = one_minus_z[-1] / (1 - shift_terminal)
            sigmas = 1 - (one_minus_z / scale_factor)
        else:
            sigmas = torch.tensor(sigmas)
        # Timesteps
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps
    

    @staticmethod
    def set_timesteps_ming_image(num_inference_steps=12, denoising_strength=1.0, shift=6.0):
        num_train_timesteps = 1000
        sigma_min = 1 / num_train_timesteps
        sigma_min = shift * sigma_min / (1 + (shift - 1) * sigma_min)
        sigma_start = sigma_min + (1.0 - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps, dtype=torch.float64)
        sigmas = (shift * sigmas / (1 + (shift - 1) * sigmas)).to(torch.float32)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_lingbot_video(num_inference_steps=100, denoising_strength=1.0, shift=None, t_thresh=None, sigma_tail_steps=0):
        sigma_min = 0.0
        sigma_max = 1.0
        shift = 5 if shift is None else shift
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        if t_thresh is not None:
            # Refinement schedule: keep the sub-threshold part of the shifted grid, pin the first
            # sigma exactly at t_thresh, then append extra low-noise steps that end at sigma_min.
            sigmas = sigmas[sigmas <= t_thresh + 1e-6]
            if sigmas.numel() == 0 or abs(float(sigmas[0]) - t_thresh) > 1e-6:
                sigmas = torch.cat([torch.tensor([t_thresh], dtype=sigmas.dtype), sigmas])
            if sigma_tail_steps > 0:
                tail_start = float(sigmas[-1])
                tail = torch.linspace(tail_start, min(sigma_min, tail_start), sigma_tail_steps + 2)[1:-1]
                sigmas = torch.cat([sigmas, tail.to(dtype=sigmas.dtype)])
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_qwen_image_lightning(num_inference_steps=100, denoising_strength=1.0, exponential_shift_mu=None, dynamic_shift_len=None):
        sigma_min = 0.0
        sigma_max = 1.0
        num_train_timesteps = 1000
        base_shift = math.log(3)
        max_shift = math.log(3)
        # Sigmas
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        # Mu
        if exponential_shift_mu is not None:
            mu = exponential_shift_mu
        elif dynamic_shift_len is not None:
            mu = FlowMatchScheduler._calculate_shift_qwen_image(dynamic_shift_len, base_shift=base_shift, max_shift=max_shift)
        else:
            mu = 0.8
        sigmas = math.exp(mu) / (math.exp(mu) + (1 / sigmas - 1))
        # Timesteps
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps
    
    @staticmethod
    def compute_empirical_mu(image_seq_len, num_steps):
        a1, b1 = 8.73809524e-05, 1.89833333
        a2, b2 = 0.00016927, 0.45666666

        if image_seq_len > 4300:
            mu = a2 * image_seq_len + b2
            return float(mu)

        m_200 = a2 * image_seq_len + b2
        m_10 = a1 * image_seq_len + b1

        a = (m_200 - m_10) / 190.0
        b = m_200 - 200.0 * a
        mu = a * num_steps + b

        return float(mu)
    
    @staticmethod
    def set_timesteps_flux2(num_inference_steps=100, denoising_strength=1.0, dynamic_shift_len=None):
        sigma_min = 1 / num_inference_steps
        sigma_max = 1.0
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps)
        if dynamic_shift_len is None:
            # If you ask me why I set mu=0.8,
            # I can only say that it yields better training results.
            mu = 0.8
        else:
            mu = FlowMatchScheduler.compute_empirical_mu(dynamic_shift_len, num_inference_steps)
        sigmas = math.exp(mu) / (math.exp(mu) + (1 / sigmas - 1))
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_fibo(num_inference_steps=30, denoising_strength=1.0, dynamic_shift_len=None):
        sigma_min = 1 / num_inference_steps
        sigma_max = 1.0
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps)
        if dynamic_shift_len is None:
            mu = 0.5
        else:
            mu = FlowMatchScheduler._calculate_shift_qwen_image(
                dynamic_shift_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15
            )
        sigmas = math.exp(mu) / (math.exp(mu) + (1 / sigmas - 1))
        timesteps = sigmas * 1000
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_flux3(num_inference_steps=16, denoising_strength=1.0, alpha=6.93, **kwargs):
        u = torch.linspace(denoising_strength, 0.0, num_inference_steps + 1)[:-1]
        sigmas = alpha * u / (1.0 + (alpha - 1.0) * u)
        timesteps = sigmas * 1000
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_ernie_image(num_inference_steps=50, denoising_strength=1.0, shift=3.0):
        sigma_min = 0.0
        sigma_max = 1.0
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        if shift is not None and shift != 1.0:
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_moss_image(num_inference_steps=50, denoising_strength=1.0, shift=1.0, training_shift=1.0):
        num_train_timesteps = 1000

        def grid(count, shift, start=1.0):
            lower = shift / (num_train_timesteps + shift - 1)
            values = torch.linspace(start, lower, count)
            return shift * values / (1 + (shift - 1) * values)

        sigmas = grid(num_inference_steps, shift, denoising_strength)
        training = grid(num_train_timesteps, training_shift).flip(0)
        upper = torch.searchsorted(training, sigmas).clamp(max=num_train_timesteps - 1)
        lower = (upper - 1).clamp(min=0)
        nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)

        sigmas = torch.unique_consecutive(training[nearest])
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_sensenova_u1(num_inference_steps=50, denoising_strength=1.0, shift=3.0):
        num_train_timesteps = 1000
        sigmas = torch.linspace(denoising_strength, 0.0, num_inference_steps + 1)[:-1]
        if shift is not None and shift != 1.0:
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_ace_step(num_inference_steps=8, denoising_strength=1.0, shift=3.0):
        num_train_timesteps = 1000
        sigma_start = denoising_strength
        sigmas = torch.linspace(sigma_start, 0.0, num_inference_steps + 1)[:-1]
        if shift is not None and shift != 1.0:
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_ace_music(num_inference_steps=15, denoising_strength=1.0, shift=1.0):
        sigmas = torch.linspace(denoising_strength, 0.0, num_inference_steps + 1)
        if shift is not None and shift != 1.0:
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_z_image(num_inference_steps=100, denoising_strength=1.0, shift=None, target_timesteps=None):
        sigma_min = 0.0
        sigma_max = 1.0
        shift = 3 if shift is None else shift
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        if target_timesteps is not None:
            target_timesteps = target_timesteps.to(dtype=timesteps.dtype, device=timesteps.device)
            for timestep in target_timesteps:
                timestep_id = torch.argmin((timesteps - timestep).abs())
                timesteps[timestep_id] = timestep
                sigmas[timestep_id] = timestep / num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_joyai_image(num_inference_steps=100, denoising_strength=1.0, shift=None):
        sigma_min = 0.0
        sigma_max = 1.0
        shift = 4.0 if shift is None else shift
        num_train_timesteps = 1000
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_hiuni(num_inference_steps=50, denoising_strength=1.0, shift=None, **kwargs):
        # Same sigma floor as FLUX.1, but N+1 points with the last dropped; step() then ends at sigma 0.
        sigma_min = 0.003 / 1.002
        shift = 4.0 if shift is None else shift
        sigma_start = sigma_min + (1.0 - sigma_min) * denoising_strength
        sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        return sigmas, sigmas * 1000

    @staticmethod
    def set_timesteps_hidream_o1_image(num_inference_steps=28, denoising_strength=1.0, shift=None, special_case=None, **kwargs):
        num_train_timesteps = 1000
        shift = 3.0 if shift is None else shift
        if special_case == "dev":
            timesteps_list = [
                999, 987, 974, 960, 945, 929, 913, 895, 877, 857, 836, 814, 790, 764, 737,
                707, 675, 640, 602, 560, 515, 464, 409, 347, 278, 199, 110, 8,
            ]
            sigmas = torch.tensor([t / 1000.0 for t in timesteps_list], dtype=torch.float32)
            timesteps = torch.tensor(timesteps_list, dtype=torch.float32)
            return sigmas, timesteps
        else:
            sigma_min = 0.0
            sigma_max = 1.0
            sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
            sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
            sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
            timesteps = sigmas * num_train_timesteps
            return sigmas, timesteps

    @staticmethod
    def set_timesteps_ideogram4(num_inference_steps=50, denoising_strength=1.0, image_resolution=(1024, 1024), mu=0.0, std=1.5, alpha=0.5):
        num_pixels = image_resolution[0] * image_resolution[1]
        known_pixels = 512 * 512
        mean = mu + alpha * math.log(num_pixels / known_pixels)
        logsnr_min = -15.0
        logsnr_max = 18.0
        t_min = 1.0 / (1 + math.exp(0.5 * logsnr_max))
        t_max = 1.0 / (1 + math.exp(0.5 * logsnr_min))
        step_intervals = torch.linspace(0.0, denoising_strength, num_inference_steps + 1, dtype=torch.float64)
        sigmas = []
        for i in range(num_inference_steps + 1):
            z = torch.special.ndtri(step_intervals[i])
            y = mean + std * z
            t_ = torch.special.expit(y)
            t_ = 1 - t_
            t_ = t_.clamp(t_min, t_max)
            sigmas.append(float(t_.to(torch.float32)))
        sigmas = torch.tensor(sigmas, dtype=torch.float32)
        one_minus_t = (1 - sigmas)[:-1].flip(0)
        sigma_start = one_minus_t[0] * denoising_strength
        if one_minus_t[0] > 0:
            one_minus_t = one_minus_t * (sigma_start / one_minus_t[0])
        sigmas = sigmas.flip(dims=(0,))
        timesteps = sigmas[:-1]
        sigmas = (1 - sigmas)[:-1]
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_ideogram4_6(num_inference_steps=12, denoising_strength=1.0, image_resolution=(1024, 1024), mu=1.25, std=2.25, alpha=0.25):
        return FlowMatchScheduler.set_timesteps_ideogram4(num_inference_steps, denoising_strength, image_resolution, mu, std, alpha)

    def set_timesteps_boogu(num_inference_steps=50, denoising_strength=1.0, sigmas=None):
        if sigmas is not None:
            sigmas = torch.tensor(sigmas, dtype=torch.float32)
            timesteps = 1 - sigmas
            return sigmas, timesteps
        t_arr = np.linspace(1-denoising_strength, 1, num_inference_steps + 1, dtype=np.float32)
        mu = 1.15
        sigma = 1
        eps = 1e-8
        t1 = 1.0 - t_arr
        t1 = np.clip(t1, eps, 1.0 - eps)
        num = math.exp(mu)
        denom = num + np.power(1.0 / t1 - 1.0, sigma)
        y = num / denom
        t_arr = 1.0 - y
        timesteps = torch.from_numpy(t_arr).float()[:-1]
        sigmas = 1 - timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_krea2(num_inference_steps=28, denoising_strength=1.0, dynamic_shift_len=None, y1=0.5, y2=1.15, mu=None):
        x1 = 256
        x2 = 6400
        sigma = 1
        ts = torch.linspace(denoising_strength, 0, num_inference_steps + 1)
        if mu is None and dynamic_shift_len is None:
            # Training
            mu = 0.8
        elif mu is None:
            # Raw
            slope = (y2 - y1) / (x2 - x1)
            mu = slope * dynamic_shift_len + (y1 - slope * x1)
        ts = math.exp(mu) / (math.exp(mu) + (1.0 / ts - 1.0) ** sigma)
        sigmas, timesteps = ts[:-1], ts[:-1]
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_ltx2(num_inference_steps=100, denoising_strength=1.0, dynamic_shift_len=None, terminal=0.1, special_case=None):
        num_train_timesteps = 1000
        if special_case == "stage2":
            sigmas = torch.Tensor([0.909375, 0.725, 0.421875])
        elif special_case == "distilled_stage1":
            sigmas = torch.Tensor([1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875])
        else:
            dynamic_shift_len = dynamic_shift_len or 4096
            sigma_shift = FlowMatchScheduler._calculate_shift_qwen_image(
                image_seq_len=dynamic_shift_len,
                base_seq_len=1024,
                max_seq_len=4096,
                base_shift=0.95,
                max_shift=2.05,
            )
            sigma_min = 0.0
            sigma_max = 1.0
            sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
            sigmas = torch.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
            sigmas = math.exp(sigma_shift) / (math.exp(sigma_shift) + (1 / sigmas - 1))
            # Shift terminal
            one_minus_z = 1.0 - sigmas
            scale_factor = one_minus_z[-1] / (1 - terminal)
            sigmas = 1.0 - (one_minus_z / scale_factor)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_minimax_h3(num_inference_steps=50, denoising_strength=1.0, shift=2.22):
        num_train_timesteps = 1000
        base = torch.linspace(denoising_strength, 0.0, num_inference_steps+1, dtype=torch.float32)[:-1]
        sigmas = shift * base / (1 + (shift - 1) * base)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_minimax_h3_pi(num_inference_steps=4, shift=12.0, **kwargs):
        max_raw_t = {2: 0.93, 4: 0.96}[num_inference_steps]
        final_step_size_scale = 0.6
        end = max_raw_t * final_step_size_scale / (num_inference_steps - 1 + final_step_size_scale)
        raw = torch.from_numpy(np.linspace(max_raw_t, end, num_inference_steps, dtype=np.float32))
        sigmas = shift * raw / (1 + (shift - 1) * raw)
        return sigmas, sigmas * 1000

    @staticmethod
    def set_timesteps_minimax_h3_image(num_inference_steps=50, denoising_strength=1.0, shift=2.22, distilled=False):
        if distilled:
            num_train_timesteps = 1000
            sample_sigmas = torch.tensor([
                1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0,
            ], dtype=torch.float32)
            timesteps = 1.0 - sample_sigmas[:-1]
            sigmas = 1.0 - timesteps
            timesteps = sigmas * num_train_timesteps
            return sigmas, timesteps
        else:
            return FlowMatchScheduler.set_timesteps_minimax_h3(num_inference_steps=num_inference_steps, denoising_strength=denoising_strength, shift=shift)

    @staticmethod
    def set_timesteps_minimax_music3(num_inference_steps=30, denoising_strength=1.0):
        num_train_timesteps = 1000
        sigmas = torch.linspace(denoising_strength, denoising_strength / num_inference_steps, num_inference_steps)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps


    @staticmethod
    def set_timesteps_vidu_s3(num_inference_steps=3, denoising_strength=1.0, special_case="avatar"):
        num_train_timesteps = 1000
        if special_case == "editing":
            sigmas = torch.Tensor([1.0, 0.75, 0.0])
        elif special_case == "refiner":
            sigmas = torch.Tensor([0.5, 0.0])
        else:
            sigmas = torch.Tensor([1.0, 0.953125, 0.75, 0.0])
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_magi2_preview(num_inference_steps=100, denoising_strength=1.0, shift=7.0):
        num_train_timesteps = 1000
        alphas = np.linspace(1, 1 / num_train_timesteps, num_train_timesteps)[::-1].copy()
        train_sigmas = torch.from_numpy(1.0 - alphas).to(dtype=torch.float32)
        sigma_min = train_sigmas[-1].item()
        sigma_max = train_sigmas[0].item()
        sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
        sigmas = np.linspace(sigma_start, sigma_min, num_inference_steps + 1)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        # Timesteps are truncated to int from the float64 sigmas, before the float32 cast.
        timesteps = torch.from_numpy(sigmas * num_train_timesteps).to(dtype=torch.int64)
        sigmas = torch.from_numpy(sigmas.astype(np.float32))
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_magi2(num_inference_steps=16, denoising_strength=1.0, shift=7.0):
        num_train_timesteps = 1000
        sigmas = torch.linspace(denoising_strength, 0.0, num_inference_steps + 1, dtype=torch.float32)[:-1]
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    @staticmethod
    def set_timesteps_yue2(num_inference_steps=100, denoising_strength=1.0):
        # YuE2's NAR flow matching uses sigmoid-shifted time with timestep_shift=1,
        # so the shifted time equals sigma directly; a linear sigma schedule matches
        # the original 32-step midpoint solver (t goes from 1 to 0).
        num_train_timesteps = 1000
        sigmas = torch.linspace(denoising_strength, 0.0, num_inference_steps + 1, dtype=torch.float32)[:-1]
        timesteps = sigmas * num_train_timesteps
        return sigmas, timesteps

    def set_training_weight(self):
        steps = 1000
        x = self.sigmas * self.num_train_timesteps
        y = torch.exp(-2 * ((x - steps / 2) / steps) ** 2)
        y_shifted = y - y.min()
        bsmntw_weighing = y_shifted * (steps / y_shifted.sum())
        if len(self.timesteps) != 1000:
            # This is an empirical formula.
            bsmntw_weighing = bsmntw_weighing * (len(self.timesteps) / steps)
            bsmntw_weighing = bsmntw_weighing + bsmntw_weighing[1]
        self.linear_timesteps_weights = bsmntw_weighing

    def set_timesteps(self, num_inference_steps=100, denoising_strength=1.0, training=False, **kwargs):
        self.sigmas, self.timesteps = self.set_timesteps_fn(
            num_inference_steps=num_inference_steps,
            denoising_strength=denoising_strength,
            **kwargs,
        )
        if training:
            self.set_training_weight()
            self.training = True
        else:
            self.training = False

    def step(self, model_output, timestep, sample, to_final=False, **kwargs):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        if to_final or timestep_id + 1 >= len(self.timesteps):
            sigma_ = 0
        else:
            sigma_ = self.sigmas[timestep_id + 1]
        prev_sample = sample + model_output * (sigma_ - sigma)
        return prev_sample
    
    def return_to_timestep(self, timestep, sample, sample_stablized):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        model_output = (sample - sample_stablized) / sigma
        return model_output
    
    def add_noise(self, original_samples, noise, timestep):
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        sample = (1 - sigma) * original_samples + sigma * noise
        return sample
    
    def training_target(self, sample, noise, timestep):
        target = noise - sample
        return target
    
    def training_weight(self, timestep):
        timestep_id = torch.argmin((self.timesteps - timestep.to(self.timesteps.device)).abs())
        weights = self.linear_timesteps_weights[timestep_id]
        return weights


class HiDreamO1FlashScheduler(FlowMatchScheduler):
    
    def __init__(self, noise_scale_start=7.5, noise_scale_end=7.5, noise_clip_std=2.5):
        self.set_timesteps_fn = HiDreamO1FlashScheduler.set_timesteps_hidream_o1_image_dev
        self.num_train_timesteps = 1000
        self.noise_clip_std = noise_clip_std
        num_steps = 28
        self.noise_scale_schedule = [
            noise_scale_start + (noise_scale_end - noise_scale_start) * i / (num_steps - 1)
            for i in range(num_steps)
        ]

    @staticmethod
    def set_timesteps_hidream_o1_image_dev(**kwargs):
        timesteps_list = [
            999, 987, 974, 960, 945, 929, 913, 895, 877, 857, 836, 814, 790, 764, 737,
            707, 675, 640, 602, 560, 515, 464, 409, 347, 278, 199, 110, 8,
        ]
        sigmas = torch.tensor([t / 1000.0 for t in timesteps_list], dtype=torch.float32)
        timesteps = torch.tensor(timesteps_list, dtype=torch.float32)
        return sigmas, timesteps

    def clip_noise(self, noise):
        if self.noise_clip_std > 0:
            noise_std = noise.std().item()
            clip_val = self.noise_clip_std * noise_std
            noise = noise.clamp(min=-clip_val, max=clip_val)
        return noise
    
    def step(self, model_output, timestep, sample, *, generator=None):
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        sigma_ = self.sigmas[timestep_id + 1] if timestep_id + 1 < len(self.sigmas) else 0
        denoised = sample - model_output * sigma

        noise_device = sample.device if generator is None else generator.device
        noise = torch.randn(denoised.shape, generator=generator, device=noise_device, dtype=denoised.dtype).to(sample.device)
        noise = self.clip_noise(noise)
        sample = sigma_ * noise * self.noise_scale_schedule[timestep_id] + (1.0 - sigma_) * denoised
        return sample


class AncestralFlowMatchScheduler(FlowMatchScheduler):

    def __init__(self, template="LTX-2", eta=1.0, s_noise=1.0, noise_seed=0, rand_device="cpu"):
        super().__init__(template)
        self.eta = eta
        self.s_noise = s_noise
        self.generator = torch.Generator(device=rand_device).manual_seed(noise_seed)

    def step(self, model_output, timestep, sample, **kwargs):
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
        sigma_ = self.sigmas[timestep_id + 1] if timestep_id + 1 < len(self.timesteps) else torch.zeros_like(sigma)
        denoised = sample.float() - model_output.float() * sigma.float()
        if sigma_ == 0:
            return denoised.to(sample.dtype)
        sigma_down = sigma_ * (1.0 + (sigma_ / sigma - 1.0) * self.eta)
        ratio = sigma_down / sigma
        prev_sample = ratio * sample.float() + (1.0 - ratio) * denoised
        alpha_next, alpha_down = 1.0 - sigma_, 1.0 - sigma_down
        renoise_coeff = (sigma_ ** 2 - sigma_down ** 2 * alpha_next ** 2 / alpha_down ** 2).clamp(min=0).sqrt()
        noise = torch.randn(sample.shape, generator=self.generator, dtype=sample.dtype, device=self.generator.device).to(sample.device)
        prev_sample = alpha_next / alpha_down * prev_sample + noise.float() * self.s_noise * renoise_coeff
        return prev_sample.to(sample.dtype)
