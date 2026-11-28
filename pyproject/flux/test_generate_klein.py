import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

import generate_klein as worker
from klein_prompt_weight import parse_prompt_weight


class KleinWorkerTests(unittest.TestCase):
    def test_requests_reuse_pipeline_and_keep_errors_on_protocol(self):
        requests = [
            {"prompt": "a red cabin", "output": "/tmp/unused.png"},
            {"prompt": "make it blue :-1.35", "output": "/tmp/unused.png", "init_image": "/tmp/source.png"},
        ]
        output = io.StringIO()
        with patch.object(worker.sys, "stdin", io.StringIO("\n".join(map(json.dumps, requests)))), \
             contextlib.redirect_stdout(output), \
             patch.object(worker.torch.cuda, "reset_peak_memory_stats"), \
             patch.object(worker, "load_pipeline") as load, \
             patch.object(worker, "generate_image") as generate:
            worker.serve_worker(worker.build_parser())
        self.assertEqual(load.call_count, 1)
        self.assertEqual(generate.call_count, 2)
        self.assertIs(generate.call_args_list[0].args[1], generate.call_args_list[1].args[1])
        self.assertEqual(generate.call_args.args[0].init_image, "/tmp/source.png")
        self.assertEqual(parse_prompt_weight(generate.call_args.args[0].prompt), ("make it blue", -1.35))
        responses = [json.loads(line.removeprefix(worker.WORKER_RESPONSE_PREFIX)) for line in output.getvalue().splitlines()]
        self.assertEqual(responses, [{"ok": True}, {"ok": True}])

    def test_reject_unsupported_options_before_model_load(self):
        for request in ({"prompt": "cat", "strength": .75}, {"prompt": "cat", "guidance_scale": 3.5}):
            output = io.StringIO()
            with patch.object(worker.sys, "stdin", io.StringIO(json.dumps(request))), \
                 contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()), \
                 patch.object(worker, "load_pipeline") as load:
                worker.serve_worker(worker.build_parser())
            load.assert_not_called()
            self.assertFalse(json.loads(output.getvalue().removeprefix(worker.WORKER_RESPONSE_PREFIX))["ok"])

    def test_generation_strips_suffix_and_rejects_invalid_decode(self):
        for edit in (False, True):
            for finite in (False, True):
                with self.subTest(edit=edit, finite=finite), tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "output.png"
                    source = Path(directory) / "source.png"
                    Image.new("RGB", (16, 16), "red").save(source)
                    args = worker.build_parser().parse_args([
                        "--prompt", "make it blue :-1.35", "--output", str(output),
                        "--seed", "42", "--width", "16", "--height", "16",
                    ] + (["--init_image", str(source)] if edit else []))
                    embeds = torch.ones(1, 2, 4)
                    decoded = torch.zeros(1, 3, 16, 16)
                    if not finite:
                        decoded[0, 0, 0, 0] = float("nan")
                    vae = SimpleNamespace(decode=lambda: (decoded,))
                    original_decode = vae.decode
                    def pipeline_call(**kwargs):
                        self.assertEqual(kwargs["prompt"], "make it blue")
                        self.assertNotIn("prompt_embeds", kwargs)
                        encoded, _ = pipe.encode_prompt(prompt=kwargs["prompt"])
                        self.assertIs(encoded, embeds)
                        self.assertEqual(kwargs["guidance_scale"], 1)
                        self.assertEqual(kwargs["image"] is not None, edit)
                        return SimpleNamespace(images=vae.decode()[0])
                    pipe = Mock(side_effect=pipeline_call)
                    pipe.vae = vae
                    pipe._execution_device = "cpu"
                    pipe.encode_prompt = Mock(return_value=(embeds, None))
                    with patch.object(worker.torch, "Generator"), \
                         patch.object(worker, "weight_clean_prediction", return_value=contextlib.nullcontext()) as weight:
                        if finite:
                            worker.generate_image(args, pipe)
                            self.assertTrue(output.exists())
                        else:
                            with self.assertRaisesRegex(RuntimeError, "VAE decoder"):
                                worker.generate_image(args, pipe)
                            self.assertFalse(output.exists())
                    pipe.encode_prompt.assert_called_once_with(prompt="make it blue")
                    weight.assert_called_once_with(pipe.scheduler, -1.35)
                    self.assertIs(vae.decode, original_decode)


if __name__ == "__main__":
    unittest.main()
