"""Exercise both JSON workers with real image I/O and CPU model substitutes."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageOps
import torch

import generate_klein
import generate_local


class EditDimensionsTests(unittest.TestCase):
    def test_worker_preserves_dimensions_and_pixels_before_encoding(self):
        # Each worker processes differently sized edits followed by text-only
        # generation in one session, to catch inherited request state as well.
        cases = [
            ("landscape", (96, 64), {}, (96, 64), (96, 64)),
            ("portrait", (48, 80), {}, (48, 80), (48, 80)),
            ("odd", (95, 63), {}, (95, 63), (96, 64)),
            ("odd portrait", (47, 81), {}, (47, 81), (48, 96)),
            ("tiny", (1, 3), {}, (1, 3), (16, 16)),
            ("width override", (95, 63), {"width": 512}, (512, 63), (512, 64)),
            ("height override", (95, 63), {"height": 80}, (95, 80), (96, 80)),
            ("both overrides", (95, 63), {"width": 80, "height": 48}, (80, 48), (80, 48)),
            ("rotated JPEG", (96, 64), {}, (64, 96), (64, 96)),
            ("imagine", None, {}, (512, 512), (512, 512)),
            ("imagine override", None, {"width": 80, "height": 48}, (80, 48), (80, 48)),
        ]
        for runner in (generate_local, generate_klein):
            with self.subTest(worker=runner.__name__), tempfile.TemporaryDirectory() as directory:
                requests, expected_sources = [], []
                for index, (name, source_size, overrides, output_size, _) in enumerate(cases):
                    payload = dict(prompt=name, output=str(Path(directory) / f"out-{index}.png"),
                                   seed=42, **overrides)
                    expected = None
                    if source_size:
                        suffix = ".jpg" if name == "rotated JPEG" else ".png"
                        source = Path(directory) / f"source-{index}{suffix}"
                        pixels = np.arange(source_size[0] * source_size[1] * 3, dtype=np.uint8)
                        image = Image.fromarray(pixels.reshape(source_size[1], source_size[0], 3))
                        if suffix == ".jpg":
                            exif = image.getexif()
                            exif[274] = 6
                            image.save(source, exif=exif)
                        else:
                            image.save(source)
                        with Image.open(source) as original:
                            expected = ImageOps.exif_transpose(original).convert("RGB")
                        if expected.size != output_size:
                            expected = expected.resize(output_size, Image.Resampling.LANCZOS)
                        payload["init_image"] = str(source)
                    requests.append(payload)
                    expected_sources.append(expected)

                current = 0

                def check_source(image):
                    expected = expected_sources[current]
                    if expected is None:
                        self.assertIsNone(image)
                        return
                    canvas = cases[current][4]
                    self.assertEqual(image.size, canvas)
                    # The input content is preserved, with only bottom/right
                    # edge pixels replicated to satisfy the model's grid.
                    actual = np.asarray(image)
                    original = np.asarray(expected)
                    np.testing.assert_array_equal(actual[:expected.height, :expected.width], original)
                    if expected.width < canvas[0]:
                        np.testing.assert_array_equal(actual[:expected.height, -1], original[:, -1])
                    if expected.height < canvas[1]:
                        np.testing.assert_array_equal(actual[-1, :expected.width], original[-1])

                def encode(tensor):
                    pixels = ((tensor[0].float().permute(1, 2, 0) + 1) * 127.5).round().byte().numpy()
                    check_source(Image.fromarray(pixels))
                    height, width = tensor.shape[-2:]
                    return torch.zeros(1, 16, height // 8, width // 8)

                def decode(latent):
                    nonlocal current
                    width, height = cases[current][4]
                    self.assertEqual(tuple(latent.shape[-2:]), (height // 8, width // 8))
                    current += 1
                    return torch.zeros(1, 3, height, width)

                models = SimpleNamespace(
                    device=torch.device("cpu"),
                    transformer=lambda **kw: torch.zeros_like(kw["img"]),
                    ae=SimpleNamespace(encode=encode, decode=decode),
                )

                def pipeline_call(**kwargs):
                    nonlocal current
                    width, height = cases[current][4]
                    self.assertEqual((kwargs["width"], kwargs["height"]), (width, height))
                    check_source(kwargs["image"])
                    current += 1
                    return SimpleNamespace(images=torch.zeros(1, 3, height, width))

                pipe = Mock(side_effect=pipeline_call)
                pipe.encode_prompt = Mock()
                pipe.vae = SimpleNamespace(decode=Mock())
                stdout, stderr = io.StringIO(), io.StringIO()
                with contextlib.ExitStack() as stack:
                    stack.enter_context(patch.object(runner.sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests)))))
                    stack.enter_context(contextlib.redirect_stdout(stdout))
                    stack.enter_context(contextlib.redirect_stderr(stderr))
                    if runner is generate_local:
                        stack.enter_context(patch.object(runner, "ResidentModels", return_value=models))
                        stack.enter_context(patch.object(runner, "encode_prompt", return_value={
                            "txt": torch.ones(1, 1, 2), "vec": torch.ones(1, 2),
                        }))
                        stack.enter_context(patch.object(runner, "_free"))
                        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
                    else:
                        stack.enter_context(patch.object(runner, "load_pipeline", return_value=pipe))
                        stack.enter_context(patch.object(runner, "weight_clean_prediction", return_value=contextlib.nullcontext()))
                        stack.enter_context(patch.object(torch, "Generator"))
                        stack.enter_context(patch.object(torch.cuda, "reset_peak_memory_stats"))
                    runner.serve_worker(runner.build_parser())

                replies = [json.loads(line.removeprefix(runner.WORKER_RESPONSE_PREFIX))
                           for line in stdout.getvalue().splitlines()]
                self.assertEqual(replies, [{"ok": True}] * len(cases))
                self.assertEqual(current, len(cases))
                sizes = [line for line in stderr.getvalue().splitlines() if line.startswith("FLUX output size:")]
                self.assertEqual(len(sizes), len(cases))
                for payload, case, logged in zip(requests, cases, sizes):
                    with self.subTest(case=case[0]), Image.open(payload["output"]) as output:
                        self.assertEqual(output.size, case[3])
                        expected = f"FLUX output size: {output.width}x{output.height}"
                        if output.size != case[4]:
                            expected += f" (padded to {case[4][0]}x{case[4][1]} for inference)"
                        self.assertEqual(logged, expected)


if __name__ == "__main__":
    unittest.main()
