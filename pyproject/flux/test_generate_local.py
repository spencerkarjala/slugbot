"""Protocol and request-lifetime tests; no GPU or model weights required."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import generate_local as runner
import torch
from PIL import Image


class PromptWeightTests(unittest.TestCase):
    def inputs(self, dtype=torch.float32, shift=False, start=0):
        return dict(
            img=torch.tensor([[[.23, -.79, 1.13]]], dtype=dtype),
            img_ids=torch.zeros(1, 1, 3), txt=torch.ones(1, 1, 2),
            txt_ids=torch.zeros(1, 1, 3), vec=torch.ones(1, 2),
            timesteps=runner.get_schedule(7, 1024, shift=shift)[start:],
            guidance=3.5,
        )

    def test_suffix(self):
        for text, expected in [
            ("e :-1.35", ("e", -1.35)), ("e:+.5", ("e", .5)),
            ("e : -2e-1 ", ("e", -.2)), ("e:0", ("e", 0.0)),
            ("e :1", ("e", 1.0)), ("time: evening ", ("time: evening ", 1.0)),
        ]:
            self.assertEqual(runner.parse_prompt_weight(text), expected)
        for text in ("e:nan", "e:-inf", "e:1e999", " :-1"):
            with self.assertRaises(ValueError):
                runner.parse_prompt_weight(text)

    def test_unit_weight_keeps_original_model_and_bitwise_output(self):
        def model(**inputs):
            return inputs["img"] * .17 + .3
        for dtype in (torch.float32, torch.bfloat16):
            inputs = self.inputs(dtype)
            expected = runner.denoise(model, **inputs)
            with patch.object(runner, "denoise", wraps=runner.denoise) as original:
                actual = runner.denoise_with_prompt_weight(model, 1.0, **inputs)
                self.assertIs(original.call_args.args[0], model)
            self.assertTrue(torch.equal(actual, expected))

    def test_weighted_clean_prediction_at_every_actual_sigma(self):
        for weight in (-1.35, 0.0, .75, 2.0):
            for shift, start in ((False, 0), (True, 0), (True, 3)):
                inputs = self.inputs(shift=shift, start=start)
                expected = inputs["img"].clone()
                before_steps = []
                for sigma, next_sigma in zip(inputs["timesteps"][:-1], inputs["timesteps"][1:]):
                    before_steps.append(expected.clone())
                    v = expected * .1 + .3
                    clean = expected - sigma * v
                    expected = (next_sigma / sigma) * expected + (1 - next_sigma / sigma) * weight * clean
                steps = iter(before_steps)

                def model(**kw):
                    torch.testing.assert_close(kw["img"], next(steps))
                    self.assertIs(kw["txt"], inputs["txt"])
                    self.assertIs(kw["y"], inputs["vec"])
                    return kw["img"] * .1 + .3

                actual = runner.denoise_with_prompt_weight(model, weight, **inputs)
                torch.testing.assert_close(actual, expected)
                self.assertIsNone(next(steps, None))

    def test_worker_strips_suffix_before_encoding_for_both_modes(self):
        # Run the actual JSON worker and generation function, substituting only
        # model computation so this integration check needs no GPU/weights.
        models = SimpleNamespace(
            device=torch.device("cpu"), transformer=lambda **kw: torch.zeros_like(kw["img"]),
            ae=SimpleNamespace(decode=lambda x: torch.zeros(1, 3, 64, 64)),
        )
        with tempfile.TemporaryDirectory() as directory:
            source = str(Path(directory) / "source.png")
            Image.new("RGB", (64, 64), "red").save(source)
            for init_image in (None, source):
                output = str(Path(directory) / "image.png")
                payload = dict(prompt="e :-1.35", output=output, width=64, height=64,
                               steps=4, seed=42, init_image=init_image, strength=.75)
                stdout = io.StringIO()
                with (
                    patch.object(sys, "stdin", io.StringIO(json.dumps(payload) + "\n")),
                    redirect_stdout(stdout), redirect_stderr(io.StringIO()),
                    patch.object(runner.torch.cuda, "is_available", return_value=True),
                    patch.object(runner.torch.cuda, "memory_allocated", return_value=0),
                    patch.object(runner, "ResidentModels", return_value=models),
                    patch.object(runner, "_free"),
                    patch.object(runner, "encode_prompt", return_value={"txt": torch.ones(1, 1, 2), "vec": torch.ones(1, 2)}) as encode,
                    patch.object(runner, "load_init_latent", return_value=torch.zeros(1, 16, 64)),
                    patch.object(runner, "denoise_with_prompt_weight", wraps=runner.denoise_with_prompt_weight) as sample,
                ):
                    runner.serve_worker(runner.build_parser())
                self.assertEqual(encode.call_args.args[0], "e")
                self.assertEqual(sample.call_args.args[1], -1.35)
                reply = json.loads(stdout.getvalue().removeprefix(runner.WORKER_RESPONSE_PREFIX))
                self.assertEqual(reply, {"ok": True})
                self.assertTrue(Path(output).exists())


class ImageValidationTests(unittest.TestCase):
    def test_nonfinite_pixels_never_become_a_black_png(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "invalid.png"
            for invalid in (float("nan"), float("inf"), float("-inf")):
                decoded = torch.zeros(1, 3, 2, 2)
                decoded[0, 0, 0, 0] = invalid
                with self.assertRaisesRegex(RuntimeError, "VAE decoder"):
                    runner.save_image(decoded, str(output))
                self.assertFalse(output.exists())

    def test_finite_black_images_are_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "black.png"
            runner.save_image(torch.full((1, 3, 2, 2), -1.0), str(output))
            with Image.open(output) as image:
                self.assertEqual(image.getextrema(), ((0, 0), (0, 0), (0, 0)))


class WorkerTests(unittest.TestCase):
    def run_worker(self, requests, generate):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests)))),
            redirect_stdout(stdout), redirect_stderr(stderr),
            patch.object(runner.torch.cuda, "is_available", return_value=True),
            patch.object(runner.torch.cuda, "memory_allocated", return_value=123),
            patch.object(runner, "ResidentModels") as load,
            patch.object(runner, "generate_image", side_effect=generate),
            patch.object(runner, "_free") as free,
        ):
            runner.serve_worker(runner.build_parser())
            self.assertIs(sys.stderr, stderr, "request progress must restore stderr")
        replies = []
        for line in stdout.getvalue().splitlines():
            self.assertTrue(line.startswith(runner.WORKER_RESPONSE_PREFIX))
            replies.append(json.loads(line.removeprefix(runner.WORKER_RESPONSE_PREFIX)))
        return replies, load, free

    def test_models_reused_and_request_options_reset(self):
        calls = []
        with tempfile.TemporaryDirectory() as directory:
            progress = Path(directory) / "progress"

            def generate(args, models):
                self.assertTrue(progress.exists())
                print("generation diagnostic")
                calls.append((args, models))

            requests = [
                {"prompt": "edit", "init_image": "source.png", "strength": 0.3, "seed": 42, "progress_file": str(progress)},
                {"prompt": "imagine", "progress_file": str(progress)},
            ]
            replies, load, free = self.run_worker(requests, generate)
            self.assertFalse(progress.exists())
        self.assertEqual(replies, [{"ok": True}, {"ok": True}])
        load.assert_called_once()
        self.assertIs(calls[0][1], calls[1][1])
        self.assertEqual(calls[0][0].init_image, "source.png")
        self.assertIsNone(calls[1][0].init_image)
        self.assertEqual(calls[1][0].seed, -1)
        self.assertEqual(free.call_count, 2)

    def test_generation_failure_cleans_progress_and_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            progress = Path(directory) / "progress"

            def fail(args, models):
                self.assertTrue(progress.exists())
                raise RuntimeError("synthetic CUDA failure")

            replies, _, _ = self.run_worker([
                {"prompt": "fail", "progress_file": str(progress)},
                {"prompt": "must not run on a failed CUDA context"},
            ], fail)
            self.assertFalse(progress.exists())
        self.assertEqual(len(replies), 1)
        self.assertFalse(replies[0]["ok"])
        self.assertIn("synthetic CUDA failure", replies[0]["error"])

    def test_invalid_requests_do_not_load_models(self):
        for payload in [[], {}, {"prompt": "slug", "worker": True}, {"prompt": "slug", "width": 0}]:
            with self.subTest(payload=payload):
                replies, load, _ = self.run_worker([payload], lambda *_: self.fail("must not generate"))
                self.assertFalse(replies[0]["ok"])
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
