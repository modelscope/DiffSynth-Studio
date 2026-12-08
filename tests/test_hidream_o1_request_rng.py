import unittest

import torch

from diffsynth.diffusion import HiDreamO1FlashScheduler
from diffsynth.diffusion.base_pipeline import BasePipeline
from diffsynth.diffusion.ddim_scheduler import DDIMScheduler
from diffsynth.pipelines.hidream_o1_image import HiDreamO1ImagePipeline, HiDreamO1ImageUnit_PromptTokenizer


NOISE_SCALE = 7.5


def run_dev(pipe, **kwargs):
    latents_before_step = []

    def predict(latents, **kwargs):
        latents_before_step.append(latents.clone())
        return torch.zeros_like(latents)

    # Run the pipeline and scheduler without loading a tokenizer or model weights.
    for unit in pipe.units:
        if isinstance(unit, HiDreamO1ImageUnit_PromptTokenizer):
            unit.process = lambda *args, **kwargs: {}
    pipe.model_fn = predict
    image = pipe(
        "test", height=32, width=32, cfg_scale=1, model_type="dev", num_inference_steps=28,
        noise_scale=NOISE_SCALE, progress_bar_cmd=iter, **kwargs,
    )
    return latents_before_step, image


class HiDreamRequestRngTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(1234)

    def test_flash_pipeline_replays_seed_after_global_draws(self):
        pipe = HiDreamO1ImagePipeline(device="cpu")
        pipe.scheduler = HiDreamO1FlashScheduler()
        first, first_image = run_dev(pipe, seed=42)
        torch.randn(97)
        different, _ = run_dev(pipe, seed=43)
        torch.randn(101)
        repeated, repeated_image = run_dev(pipe, seed=42)

        self.assertGreater(pipe.scheduler.sigmas[1].item(), 0)
        torch.testing.assert_close(first[0], repeated[0], rtol=0, atol=0)
        for step, (actual, expected) in enumerate(zip(first[1:], repeated[1:], strict=True)):
            torch.testing.assert_close(
                actual, expected, rtol=0, atol=0,
                msg=lambda message: f"Latents after denoise step {step} differ. {message}",
            )
        self.assertEqual(first_image.tobytes(), repeated_image.tobytes())
        self.assertFalse(torch.equal(first[0], different[0]))
        self.assertFalse(torch.equal(first[1], different[1]))

    def assert_flash_pipeline_advances_cpu_stream(self, device, dtype):
        pipe = HiDreamO1ImagePipeline(device=device, torch_dtype=dtype)
        pipe.scheduler = HiDreamO1FlashScheduler()
        actual, _ = run_dev(pipe, seed=0)

        generator = torch.Generator(device="cpu").manual_seed(0)
        expected = NOISE_SCALE * torch.randn(actual[0].shape, generator=generator, dtype=dtype).to(device)
        torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
        for step, latents in enumerate(actual[1:]):
            expected = pipe.scheduler.step(
                torch.zeros_like(expected), pipe.scheduler.timesteps[step], expected, generator=generator,
            )
            torch.testing.assert_close(latents, expected, rtol=0, atol=0)

    def test_flash_pipeline_advances_one_stream(self):
        self.assert_flash_pipeline_advances_cpu_stream("cpu", torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_flash_pipeline_default_cpu_rng_with_cuda_latents(self):
        self.assert_flash_pipeline_advances_cpu_stream("cuda", torch.float32)

    def test_flash_pipeline_without_seed_uses_fresh_streams(self):
        pipe = HiDreamO1ImagePipeline(device="cpu")
        pipe.scheduler = HiDreamO1FlashScheduler()
        global_state = torch.get_rng_state()
        first, _ = run_dev(pipe)
        second, _ = run_dev(pipe)

        self.assertTrue(torch.equal(global_state, torch.get_rng_state()))
        self.assertFalse(torch.equal(first[0], second[0]))
        self.assertFalse(torch.equal(first[1], second[1]))

    def test_flash_scheduler_advances_generator_at_same_timestep(self):
        scheduler = HiDreamO1FlashScheduler(noise_scale_start=1, noise_scale_end=1, noise_clip_std=0)
        scheduler.set_timesteps()
        sample = torch.zeros((2, 16), dtype=torch.float64)
        generator = torch.Generator(device="cpu").manual_seed(5)
        reference = torch.Generator(device="cpu").manual_seed(5)

        for _ in range(2):
            actual = scheduler.step(sample, scheduler.timesteps[0], sample, generator=generator)
            expected = scheduler.sigmas[1] * torch.randn(sample.shape, generator=reference, dtype=sample.dtype)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_flash_scheduler_without_generator_uses_global_rng(self):
        scheduler = HiDreamO1FlashScheduler()
        scheduler.set_timesteps()
        sample = torch.zeros((2, 16))
        global_state = torch.get_rng_state()
        first = scheduler.step(sample, scheduler.timesteps[0], sample)
        self.assertFalse(torch.equal(global_state, torch.get_rng_state()))

        torch.set_rng_state(global_state)
        repeated = scheduler.step(sample, scheduler.timesteps[0], sample)
        torch.testing.assert_close(first, repeated, rtol=0, atol=0)

    def test_default_flow_match_preserves_unseeded_noise(self):
        pipe = HiDreamO1ImagePipeline(device="cpu")
        global_state = torch.get_rng_state()
        expected = NOISE_SCALE * torch.randn((1, 3, 32, 32), dtype=pipe.torch_dtype)
        expected_state = torch.get_rng_state()

        torch.set_rng_state(global_state)
        actual, _ = run_dev(pipe)
        torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(expected_state, torch.get_rng_state()))

    def test_base_step_preserves_ddim_call(self):
        pipe = BasePipeline(device="cpu")
        scheduler = DDIMScheduler()
        sample = torch.ones((2, 16))
        prediction = sample * 0.5
        expected = scheduler.step(prediction, scheduler.timesteps[0], sample)

        actual = pipe.step(scheduler, sample, progress_id=0, noise_pred=prediction)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
