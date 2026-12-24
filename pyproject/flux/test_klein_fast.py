import contextlib
import io
import json
from pathlib import Path
import tempfile
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import generate_klein as worker
from klein_fast import FastKlein, KleinRotary, completed_step_progress, encode_prompt, transformer_flux2


class FastKleinTests(unittest.TestCase):
    def test_progress_waits_for_cuda_off_the_inference_thread(self):
        ready, waiting, closed = Event(), Event(), Event()
        caller = get_ident()
        calls = []

        def synchronize():
            calls.append(get_ident())
            waiting.set()
            ready.wait(timeout=5)

        @contextlib.contextmanager
        def original(total):
            try:
                yield SimpleNamespace(update=lambda: calls.append("update"))
            finally:
                closed.set()

        pipe = SimpleNamespace(progress_bar=original)
        try:
            with patch.object(torch.cuda, "Event") as event:
                event.return_value.synchronize.side_effect = synchronize
                with completed_step_progress(pipe):
                    with pipe.progress_bar(total=2) as bar:
                        bar.update()
                        bar.update()
                self.assertIs(pipe.progress_bar, original)
                self.assertEqual(event.return_value.record.call_count, 2)
                self.assertTrue(waiting.wait(timeout=2))
                self.assertNotEqual(calls[0], caller)
                self.assertNotIn("update", calls)
        finally:
            ready.set()
        self.assertTrue(closed.wait(timeout=2))
        self.assertEqual(calls, [calls[0], "update", calls[0], "update"])

    def test_frame_transport_preserves_rgb_crop_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "frame.rgba"
            dst = Path(tmp) / "edit.rgba"
            args = worker.build_parser().parse_args([
                "--fast", "--init_image", str(src), "--output", str(dst),
                "--prompt", "kettle", "--width", "16",
            ])
            args.frame_size = [7, 3]
            worker.validate_args(args)
            def echo_image(image, **kwargs):
                self.assertEqual(image.size, (16, 16))
                rgb = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                return SimpleNamespace(images=rgb.view(1, 16, 16, 3).permute(0, 3, 1, 2) / 255)

            pipe = Mock(side_effect=echo_image, encode_prompt=Mock(), progress_bar=Mock(),
                        vae=SimpleNamespace(decode=Mock()))
            fast = Mock()
            fast.activate.return_value = contextlib.nullcontext()
            with patch.object(torch, "Generator"):
                for red in (35, 210):
                    src.write_bytes(bytes([red, 10, 120, 0]) * 21)
                    worker.generate_image(args, pipe, fast)
                    self.assertEqual(dst.read_bytes(), bytes([red, 10, 120, 255]) * (16 * 3))
                src.write_bytes(b"short")
                with self.assertRaisesRegex(ValueError, "frame length"):
                    worker.generate_image(args, pipe, fast)
            for size in ([7], [7, -3], [True, 3], "7x3"):
                args.frame_size = size
                with self.assertRaisesRegex(ValueError, "frame_size"):
                    worker.validate_args(args)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_rotary_matches_native(self):
        rotary = KleinRotary()
        if rotary.rotate is None:
            self.skipTest("Triton unavailable")
        rotary.rotate = Mock(wraps=rotary.rotate)
        x = torch.randn(1, 517, 24, 128, device="cuda", dtype=torch.bfloat16)
        freqs = tuple(torch.randn(517, 128, device="cuda") for _ in range(2))
        expected = rotary.native(x, freqs, sequence_dim=1)
        torch.testing.assert_close(rotary(x, freqs, sequence_dim=1), expected, rtol=0, atol=0)
        rotary.rotate.assert_called_once()
        # A failed first compilation must fall back without dropping the resident model.
        rotary.rotate.side_effect = RuntimeError("compiler unavailable")
        with contextlib.redirect_stderr(io.StringIO()):
            torch.testing.assert_close(rotary(x, freqs, sequence_dim=1), expected, rtol=0, atol=0)
        self.assertIsNone(rotary.rotate)

    @torch.inference_mode()
    def test_truncated_encoder_matches_native_hidden_states(self):
        config = Qwen3Config(
            num_hidden_layers=30, hidden_size=16, intermediate_size=32,
            head_dim=8, num_attention_heads=2, num_key_value_heads=2, vocab_size=32,
            layer_types=["full_attention"] * 30,
        )
        encoder = Qwen3ForCausalLM(config).eval()
        tokenizer = Mock(return_value={
            "input_ids": torch.tensor([[3, 2, 5, 6, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
        })
        native = worker.Flux2KleinPipeline._get_qwen3_prompt_embeds
        pipe = SimpleNamespace(text_encoder=encoder, tokenizer=tokenizer,
                               _get_qwen3_prompt_embeds=native, _execution_device=torch.device("cpu"))
        norm, layers = encoder.model.norm, encoder.model.layers
        expected = native(encoder, tokenizer, "kettle")
        with patch.object(encoder.lm_head, "forward", side_effect=AssertionError), \
             patch.object(layers[27], "forward", side_effect=AssertionError):
            torch.testing.assert_close(encode_prompt(pipe, "kettle"), expected, rtol=0, atol=0)
        tokenizer.side_effect = ValueError("bad prompt")
        with self.assertRaisesRegex(ValueError, "bad prompt"):
            encode_prompt(pipe, "broken")
        self.assertIs(encoder.model.norm, norm)
        self.assertIs(encoder.model.layers, layers)

    def test_prompt_cache_is_bounded_and_reuses_recent_prompts(self):
        fast = FastKlein(Mock())
        with patch("klein_fast.encode_prompt", side_effect=lambda _, prompt: object()) as encode:
            first = fast.embeddings("one")
            for prompt in ("two", "three", "four"):
                fast.embeddings(prompt)
            self.assertIs(fast.embeddings("one"), first)
            fast.embeddings("five")
            self.assertIs(fast.embeddings("one"), first)
            fast.embeddings("two")
            self.assertEqual(encode.call_count, 6)

    def test_worker_switches_without_reloading_or_leaking_fast_mode(self):
        requests = [
            {"prompt": "kettle", "fast": True},
            {"prompt": "kettle", "fast": True, "init_image": "frame.png"},
            {"prompt": "kettle", "init_image": "src.png"},
        ]
        responses = io.StringIO()
        with patch("sys.stdin", io.StringIO("\n".join(map(json.dumps, requests)))), \
             contextlib.redirect_stdout(responses), contextlib.redirect_stderr(io.StringIO()), \
             patch.object(worker, "load_pipeline") as load, patch.object(worker, "FastKlein") as fast, \
             patch.object(worker, "generate_image") as generate, patch.object(worker.torch, "cuda") as cuda, \
             patch.object(worker.gc, "collect") as collect:
            cuda.memory_allocated.return_value = cuda.max_memory_allocated.return_value = 0
            worker.serve_worker(worker.build_parser())
        load.assert_called_once()
        fast.assert_called_once_with(load.return_value)
        self.assertEqual(generate.call_count, 3)
        for call in generate.call_args_list[:2]:
            self.assertIs(call.args[2], fast.return_value)
        self.assertEqual(generate.call_args_list[1].args[0].init_image, "frame.png")
        self.assertIsNone(generate.call_args.args[2])
        collect.assert_called_once()
        cuda.empty_cache.assert_called_once()
        self.assertEqual(responses.getvalue().count('"ok": true'), 3)

    def test_fast_mode_supports_edits_but_requires_residency(self):
        args = worker.build_parser().parse_args(["--fast", "--prompt", "kettle", "--init_image", "kettle.png"])
        worker.validate_args(args)
        args.offload = True
        with self.assertRaisesRegex(ValueError, "resident Klein"):
            worker.validate_args(args)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA graph support")
    @torch.inference_mode()
    def test_graph_refreshes_all_inputs_and_restores_forward(self):
        class Denoiser(torch.nn.Module):
            def forward(self, hidden_states, timestep, encoder_hidden_states, return_dict):
                return (hidden_states * timestep + encoder_hidden_states,)

        net = Denoiser()
        native = transformer_flux2.apply_rotary_emb
        fast = FastKlein(SimpleNamespace(transformer=net, _execution_device=torch.device("cuda")))
        for i in range(1, 6):
            with fast.activate(512, 512):
                a, b, c = (torch.full((4,), float(i + j), device="cuda") for j in range(3))
                pred, = net(hidden_states=a, timestep=b, encoder_hidden_states=c, return_dict=False)
                torch.testing.assert_close(pred, a * b + c)
            self.assertNotIn("forward", net.__dict__)
        self.assertIsNotNone(fast.denoiser.graph)
        text_graph = fast.denoiser
        for size in [(512, 512), (320, 208)]:
            for i in range(1, 6):
                with fast.activate(*size, edit=True):
                    # A fresh reference is appended to the same noisy latent each frame.
                    latent = torch.zeros(4, device="cuda")
                    inputs = torch.cat((latent, latent + i))
                    pred, = net(hidden_states=inputs, timestep=latent.new_ones(1),
                                encoder_hidden_states=latent.new_zeros(1), return_dict=False)
                    torch.testing.assert_close(pred, inputs)
            self.assertIsNot(fast.denoiser, text_graph)
            self.assertIsNotNone(fast.denoiser.graph)
        with fast.activate(1280, 1024, edit=True):
            self.assertNotIn("forward", net.__dict__)
            self.assertIsNone(fast.denoiser)
        with fast.activate(384, 512):
            self.assertNotIn("forward", net.__dict__)
        with self.assertRaisesRegex(ValueError, "failed"):
            with fast.activate(512, 512):
                self.assertIs(transformer_flux2.apply_rotary_emb, fast.rotary)
                raise ValueError("failed")
        self.assertNotIn("forward", net.__dict__)
        self.assertIs(transformer_flux2.apply_rotary_emb, native)


if __name__ == "__main__":
    unittest.main()
