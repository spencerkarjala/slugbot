import unittest

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel

from klein_prompt_weight import parse_prompt_weight, weight_clean_prediction


def scheduler():
    result = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    result.set_timesteps(4, sigmas=[1.0, .75, .5, .25], mu=1.15)
    result.set_begin_index(0)
    return result


class PromptWeightTests(unittest.TestCase):
    def test_suffix_and_unchanged_plain_prompt(self):
        for prompt, expected in [
            ('e :-1.35', ('e', -1.35)), ('e:+.5', ('e', .5)),
            ('e : -2e-1  ', ('e', -.2)), ('e :0', ('e', 0.0)),
            ('e :1', ('e', 1.0)), ('time: evening ', ('time: evening ', 1.0)),
            ('(cat:1.2)', ('(cat:1.2)', 1.0)),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_prompt_weight(prompt), expected)
        for prompt in ('e :nan', 'e :-inf', 'e :1e999', ' :-1'):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                parse_prompt_weight(prompt)

    def test_each_step_scales_x0_using_current_shifted_sigma(self):
        for weight in (-1.35, 0.0, .75, 2.0):
            s = scheduler()
            self.assertNotEqual(s.sigmas[1].item(), .75)
            x = torch.tensor([[[.2, -.7, 1.1]]])
            with weight_clean_prediction(s, weight):
                for i, timestep in enumerate(s.timesteps):
                    v = x * .1 + .3
                    sigma, next_sigma = s.sigmas[i:i+2]
                    clean = x - sigma * v
                    # Independent Euler form: interpolate toward weighted x0.
                    expected = (next_sigma / sigma) * x + (1 - next_sigma / sigma) * weight * clean
                    x_next = s.step(v, timestep, x, return_dict=False)[0]
                    torch.testing.assert_close(x_next, expected, rtol=1e-5, atol=1e-6)
                    self.assertEqual(s.step_index, i + 1)
                    x = x_next
            self.assertNotIn('step', s.__dict__)

    def test_nonzero_begin_index_and_cleanup_on_error(self):
        s = scheduler()
        s.set_begin_index(2)
        original = s.step
        with self.assertRaisesRegex(RuntimeError, 'stop'):
            with weight_clean_prediction(s, -1.35):
                x = torch.ones(1, 2)
                sigma, next_sigma = s.sigmas[2:4]
                actual = s.step(torch.zeros_like(x), s.timesteps[2], x, return_dict=False)[0]
                expected = x + (next_sigma - sigma) * (x - (-1.35 * x)) / sigma
                torch.testing.assert_close(actual, expected)
                raise RuntimeError('stop')
        self.assertEqual(s.step, original)

    def test_unit_weight_is_bitwise_original_path(self):
        for dtype in (torch.float32, torch.bfloat16):
            baseline, weighted = scheduler(), scheduler()
            x = torch.tensor([[[.23, -.79, 1.13]]], dtype=dtype)
            y = x.clone()
            original = weighted.step
            with weight_clean_prediction(weighted, 1.0):
                self.assertEqual(weighted.step, original)
                self.assertNotIn('step', weighted.__dict__)
                for timestep in baseline.timesteps:
                    x = baseline.step(x * .17 + .3, timestep, x, return_dict=False)[0]
                    y = weighted.step(y * .17 + .3, timestep, y, return_dict=False)[0]
                    self.assertTrue(torch.equal(x, y))

    def test_tiny_klein_pipeline_baseline_pixels_and_negative_weight(self):
        # Exercise the real pinned pipeline/scheduler without model downloads.
        torch.manual_seed(42)
        torch.set_num_threads(1)
        transformer = Flux2Transformer2DModel(
            in_channels=8, num_layers=1, num_single_layers=1,
            attention_head_dim=16, num_attention_heads=2,
            joint_attention_dim=32, axes_dims_rope=(4, 4, 4, 4),
            guidance_embeds=False,
        )
        vae = AutoencoderKLFlux2(
            block_out_channels=(8, 8), latent_channels=2,
            down_block_types=('DownEncoderBlock2D',) * 2,
            up_block_types=('UpDecoderBlock2D',) * 2,
            norm_num_groups=4, layers_per_block=1,
        )
        pipe = Flux2KleinPipeline(
            scheduler=scheduler(), vae=vae, transformer=transformer,
            text_encoder=None, tokenizer=None, is_distilled=True,
        )
        pipe.set_progress_bar_config(disable=True)
        embeds = torch.randn(1, 4, 32)
        original_embeds = embeds.clone()
        def run():
            return pipe(prompt_embeds=embeds, guidance_scale=1.0,
                        height=16, width=16, num_inference_steps=4,
                        generator=torch.Generator().manual_seed(123), output_type='np').images
        baseline = run()
        with weight_clean_prediction(pipe.scheduler, 1.0):
            self.assertTrue(np.array_equal(run(), baseline))
        with weight_clean_prediction(pipe.scheduler, -1.35):
            negative = run()
        self.assertTrue(np.isfinite(negative).all())
        self.assertFalse(np.array_equal(negative, baseline))
        self.assertTrue(torch.equal(embeds, original_embeds))


if __name__ == '__main__':
    unittest.main()
