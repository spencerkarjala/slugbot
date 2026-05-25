#!/usr/bin/env python
"""
Generate audio using Stability AI's Stable Audio 3 models via the
`stable-audio-3` package.

Usage:
  uv run generate.py --model medium --prompt "128 BPM tech house drum loop" --output output.wav
"""
import argparse
import atexit
import gc
import os
import sys
from typing import TextIO

# Python 3.12.x has a known segfault in deduce_unreachable when collecting
# cycles touched by PyTorch/CUDA extensions. This is a one-shot subprocess —
# refcounting handles all real cleanup; the OS reclaims the rest on exit.
gc.disable()

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torchaudio
from stable_audio_3 import StableAudioModel


VALID_MODELS = (
    "medium",
    "medium-base",
    "small-music",
    "small-music-base",
    "small-sfx",
    "small-sfx-base",
)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate audio with Stable Audio 3")
    parser.add_argument("--model", required=True, choices=VALID_MODELS)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative_prompt", default="")
    parser.add_argument("--output", default="output.wav")
    parser.add_argument("--length", type=float, default=30.0)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cfg_scale", type=float, default=1.0)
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

    negative_prompt = args.negative_prompt or None

    print(
        f"Generating {args.length}s audio with {args.steps} steps "
        f"and cfg_scale={args.cfg_scale}...",
        flush=True,
    )
    audio = model.generate(
        prompt=args.prompt,
        negative_prompt=negative_prompt,
        duration=args.length,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        apg_scale=args.apg_scale,
        seed=seed,
        init_audio=init_audio,
        init_noise_level=args.init_noise_level,
        inpaint_audio=inpaint_audio,
        inpaint_mask_start_seconds=args.inpaint_start,
        inpaint_mask_end_seconds=args.inpaint_end,
    )

    # generate() returns shape [batch, channels, samples]; batch_size defaults to 1.
    # Peak-normalize to [-1, 1] and quantize to int16 so FLAC (integer-only) writes cleanly.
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
