#!/usr/bin/env python
"""Stable Audio 3 Medium runner.

Loads the medium model in fp16 (~4.6 GB on GPU) — fits comfortably on 10 GB
once the upstream loader is patched to halve precision before moving to device.

Usage:
  uv run generate.py --prompt "128 BPM tech house" --output out.flac
"""
import gc

# Python 3.12.x has a known segfault in deduce_unreachable when collecting
# cycles touched by PyTorch/CUDA extensions. This is a one-shot subprocess —
# refcounting handles all real cleanup; the OS reclaims the rest on exit.
gc.disable()

import argparse
import atexit
import os
import sys
from typing import TextIO

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torchaudio
from stable_audio_3 import StableAudioModel


class ProgressWriter:
    """Wraps a stream to capture tqdm-style \\r progress lines into a file."""

    def __init__(self, stream: TextIO, fname: str) -> None:
        self._stream = stream
        self._fname = fname

    def write(self, data: str) -> None:
        self._stream.write(data)
        if not data or data[0] != "\r":
            return
        try:
            with open(self._fname, "w") as f:
                f.write("`" + data[1:].rstrip("\n") + "`")
        except Exception:
            pass

    def flush(self) -> None:
        self._stream.flush()


VALID_MODELS = (
    "medium",
    "medium-base",
    "small-music",
    "small-music-base",
    "small-sfx",
    "small-sfx-base",
)


def vram_gb() -> float:
    return torch.cuda.memory_allocated() / 1024**3


def build_multi_conditioning(model, prompts, duration, device):
    """Encode each prompt through the text conditioner and concatenate their
    cross-attention embeddings (and masks) along the sequence axis, returning a
    conditioning_tensors dict the low-level generate() path accepts. The model
    then cross-attends to all prompts in one generation. Returns None for an
    empty list."""
    if not prompts:
        return None
    base = None
    embs, masks = [], []
    for p in prompts:
        ct = model.model.conditioner([{"prompt": p, "seconds_total": duration}], device)
        if base is None:
            base = ct
        emb, mask = ct["prompt"]
        embs.append(emb)
        masks.append(mask)
    out = dict(base)  # keep seconds_total etc., replace the prompt embeddings
    out["prompt"] = (torch.cat(embs, dim=1), torch.cat(masks, dim=1))
    return out


def pad_prompt_to(ct, target_len):
    """Pad a conditioning dict's cross-attn sequence up to target_len with masked
    zero tokens. CFG stacks positive and negative conditioning on the batch axis
    and builds the null embed as zeros_like(positive), so the two must share a
    sequence length — this lets unequal prompt counts coexist."""
    emb, mask = ct["prompt"]
    cur = emb.shape[1]
    if cur >= target_len:
        return ct
    pad = target_len - cur
    emb = torch.nn.functional.pad(emb, (0, 0, 0, pad))      # pad sequence dim
    mask = torch.nn.functional.pad(mask, (0, pad))          # padded tokens stay masked
    out = dict(ct)
    out["prompt"] = (emb, mask)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stable Audio 3 with INT8 quantization")
    parser.add_argument("--model", default="medium", choices=VALID_MODELS)
    parser.add_argument("--prompt", action="append", required=True,
                        help="positive prompt; repeat to attend to multiple prompts at once")
    parser.add_argument("--negative_prompt", action="append", default=None,
                        help="negative prompt; repeat for multiple")
    parser.add_argument("--output", default="output.flac")
    parser.add_argument("--length", type=float, default=30.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=7.0)
    parser.add_argument("--apg_scale", type=float, default=1.0)
    parser.add_argument("--init_noise_level", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--init_audio", default=None)
    parser.add_argument("--inpaint_audio", default=None)
    parser.add_argument("--inpaint_start", type=float, default=None)
    parser.add_argument("--inpaint_end", type=float, default=None)
    parser.add_argument("--progress_file", default=None)
    args = parser.parse_args()

    if args.progress_file:
        try:
            open(args.progress_file, "w").close()
        except Exception:
            pass

        def _cleanup():
            try:
                os.remove(args.progress_file)
            except OSError:
                pass

        atexit.register(_cleanup)
        sys.stderr = ProgressWriter(sys.stderr, args.progress_file)

    seed = args.seed
    if seed < -1:
        raise ValueError("Seed must be >= -1")
    if seed == -1:
        seed = int(np.random.randint(0, 2**31 - 1))
    print(f"Using seed: {seed}", flush=True)

    print(f"Loading Stable Audio 3 model '{args.model}'...", flush=True)
    model = StableAudioModel.from_pretrained(args.model)
    print(f"VRAM after load: {vram_gb():.2f} GB", flush=True)

    init_audio = None
    if args.init_audio:
        print(f"Loading init audio from '{args.init_audio}'", flush=True)
        waveform, sr = torchaudio.load(args.init_audio)
        init_audio = (sr, waveform)

    inpaint_audio = None
    if args.inpaint_audio:
        print(f"Loading inpaint audio from '{args.inpaint_audio}'", flush=True)
        waveform, sr = torchaudio.load(args.inpaint_audio)
        inpaint_audio = (sr, waveform)

    prompts = args.prompt                     # list (action="append")
    neg_prompts = args.negative_prompt or []  # list or []

    print(
        f"Generating {args.length}s audio with {args.steps} steps, "
        f"cfg_scale={args.cfg_scale}, {len(prompts)} prompt(s) / "
        f"{len(neg_prompts)} negative(s)...",
        flush=True,
    )
    # The upstream `sample_size` default of 5,292,032 samples = exactly 120s at
    # 44.1 kHz, capping `_adapt_sample_size` and silently truncating anything
    # longer. Override so duration is the real ceiling (with 30s headroom for
    # alignment / padding inside the upstream).
    sr = model.model.sample_rate
    sample_size = int((args.length + 30.0) * sr)

    common = dict(
        duration=args.length,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        apg_scale=args.apg_scale,
        seed=seed,
        sample_size=sample_size,
        init_audio=init_audio,
        init_noise_level=args.init_noise_level,
        inpaint_audio=inpaint_audio,
        inpaint_mask_start_seconds=args.inpaint_start,
        inpaint_mask_end_seconds=args.inpaint_end,
    )

    if len(prompts) > 1 or len(neg_prompts) > 1:
        # Multi-prompt: build combined cross-attention conditioning and feed the
        # low-level path. Positive and negative must share a sequence length, so
        # pad the shorter to match.
        device = model.device
        pos_ct = build_multi_conditioning(model, prompts, args.length, device)
        neg_ct = build_multi_conditioning(model, neg_prompts, args.length, device)
        if neg_ct is not None:
            target_len = max(pos_ct["prompt"][0].shape[1], neg_ct["prompt"][0].shape[1])
            pos_ct = pad_prompt_to(pos_ct, target_len)
            neg_ct = pad_prompt_to(neg_ct, target_len)
        print(f"  multi-prompt cross-attn seq len: {pos_ct['prompt'][0].shape[1]}", flush=True)
        audio = model.generate(
            conditioning_tensors=pos_ct,
            negative_conditioning_tensors=neg_ct,
            **common,
        )
    else:
        audio = model.generate(
            prompt=prompts[0],
            negative_prompt=(neg_prompts[0] if neg_prompts else None),
            **common,
        )
    print(f"VRAM peak during generation: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB", flush=True)

    sample_rate = model.model.sample_rate
    out = audio[0].to(torch.float32).cpu()
    peak = torch.max(torch.abs(out))
    if peak > 0:
        out = out / peak
    out = out.clamp(-1, 1).mul(32767).to(torch.int16)
    torchaudio.save(args.output, out, sample_rate)
    print(f"Saved audio to {args.output}", flush=True)


if __name__ == "__main__":
    main()
