from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from diffusers.models.transformers import transformer_flux2

import generate_klein as worker
from klein_fast import FastKlein
from klein_frames import FrameCache, FrameKey, changed_patches


class FrameCacheTests(unittest.TestCase):
    def test_release_does_not_render_and_oom_retries_same_seed(self):
        args = worker.build_parser().parse_args(["--fast", "--init_image", "frame.rgba",
                                                 "--prompt", "test", "--seed", "12"])
        args.frame_size = [512, 512]
        args.frame_cache = "release"
        worker.validate_args(args)
        fast = FastKlein(None)
        fast.frames = object()
        with patch.object(worker, "generate_image") as generate:
            worker.run_request(args, None, fast)
            generate.assert_not_called()
            self.assertIsNone(fast.frames)
        args.frame_cache = "reuse"
        fast.frames = object()
        calls = []

        def render(args, pipe, fast):
            calls.append((args.frame_cache, args.seed))
            if fast.frames is not None:
                raise torch.cuda.OutOfMemoryError()

        with patch.object(worker, "generate_image", render), patch.object(torch.cuda, "empty_cache"):
            worker.run_request(args, None, fast)
        self.assertEqual(calls, [("reuse", 12), (None, 12)])
        args.seed = -1
        args.frame_cache = "reuse"
        with self.assertRaisesRegex(ValueError, "seeded"):
            worker.validate_args(args)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA streams")
    def test_fast_context_restores_transformer_on_final_frame(self):
        net = torch.nn.Identity()
        fast = FastKlein(SimpleNamespace(transformer=net, _execution_device=torch.device("cuda")))
        key = FrameKey("clip", "test", 1, (128, 128), 4)
        fast.frames = FrameCache(key, (8, 8))
        original = transformer_flux2.dispatch_attention_fn
        with fast.activate(128, 128, edit=True, frame_key=key, last=True):
            self.assertIn("forward", net.__dict__)
            self.assertIsNot(transformer_flux2.dispatch_attention_fn, original)
        self.assertIsNone(fast.frames)
        self.assertNotIn("forward", net.__dict__)
        self.assertIs(transformer_flux2.dispatch_attention_fn, original)

    def test_moving_edges_and_scene_cut(self):
        ref = torch.zeros(1, 40, 2)
        src = ref.clone()
        src[0, 14] = 1
        self.assertEqual(changed_patches(ref, src, (5, 8)).tolist(),
                         [5, 6, 7, 13, 14, 15, 21, 22, 23])
        self.assertEqual(changed_patches(ref, ref + 1, (5, 8)).numel(), 40)
        self.assertEqual(changed_patches(ref, src + 0.08, (5, 8)).numel(), 40)

    def test_partial_steps_keep_full_context_and_do_not_mutate_anchor(self):
        cache = FrameCache("clip", (5, 8))
        records = []

        def attention(q, k, v, **kwargs):
            records.append((q.shape[1], k.clone(), v.clone()))
            return q

        def forward(hidden_states, encoder_hidden_states, img_ids, txt_ids, timestep):
            tokens = torch.cat([encoder_hidden_states, hidden_states], 1)
            ids = torch.cat([txt_ids, img_ids], 1)
            torch.testing.assert_close(tokens[:, :, 0], ids[:, :, 0])
            transformer_flux2.dispatch_attention_fn(tokens, tokens + timestep, tokens - timestep)
            return (hidden_states + timestep,)

        net = SimpleNamespace(forward=forward)
        ids = torch.arange(144).view(1, -1, 1).float()

        def render(src):
            with cache.activate(net):
                return [net.forward(hidden_states=src, encoder_hidden_states=ids[:, :64].expand(-1, -1, 2),
                                    img_ids=ids[:, 64:], txt_ids=ids[:, :64], timestep=t)[0] for t in (5, 3)]

        src = ids[:, 64:].expand(-1, -1, 2).clone()
        changed = src.clone()
        changed[:, 40 + 14, 1] += 2
        with patch.object(transformer_flux2, "dispatch_attention_fn", attention):
            render(src)
            for _ in range(2):
                edited = render(changed)
                self.assertEqual(cache.updated, 9)
                for i, t in enumerate((5, 3)):
                    torch.testing.assert_close(edited[i], changed + t)
                    count, k, v = records[-2 + i]
                    self.assertLess(count, 144)
                    self.assertEqual(k.shape[1], 144)
                    torch.testing.assert_close(k[:, 64:], changed + t)
                    torch.testing.assert_close(v[:, 64:], changed - t)
                    torch.testing.assert_close(cache.layers[i][0], records[i][1])
            cut = src.clone()
            cut[:, 40:, 1] += 1
            render(cut)
            self.assertEqual(cache.updated, 40)
            self.assertEqual(len(cache.layers), 2)
            self.assertIs(net.forward, forward)
            self.assertIs(transformer_flux2.dispatch_attention_fn, attention)

    def test_memory_budget_and_clip_isolation(self):
        fast = FastKlein(None)
        with patch.object(torch.cuda, "mem_get_info", return_value=(6 << 30, 24 << 30)), \
             patch.object(torch.cuda, "memory_allocated", return_value=0), \
             patch.object(torch.cuda, "memory_reserved", return_value=0):
            fast.prepare_frames(512, 512, FrameKey("clip", "test", 1, (512, 512), 4), False)
            first = fast.frames
            self.assertIsNotNone(first)
            fast.prepare_frames(512, 512, FrameKey("clip", "test", 1, (512, 512), 4), False)
            self.assertIs(fast.frames, first)
            fast.prepare_frames(512, 512, FrameKey("other", "test", 1, (512, 512), 4), False)
            self.assertIsNot(fast.frames, first)
            fast.prepare_frames(1024, 1024, FrameKey("large", "test", 1, (512, 512), 4), False)
            self.assertIsNone(fast.frames)
            with patch.object(torch.cuda, "mem_get_info", return_value=(2 << 30, 24 << 30)):
                fast.prepare_frames(512, 512, FrameKey("tight", "test", 1, (512, 512), 4), False)
                self.assertIsNone(fast.frames)
