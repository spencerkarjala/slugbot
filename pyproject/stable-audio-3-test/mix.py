#!/usr/bin/env python
"""Stable Audio 3 sandbox: latent-space mix of two audio clips.

  input A
      ↓  pretransform.encode
  lat_a
              \\
               +--  lat_a tiled to T_max
               +--  lat_b tiled to T_max     →   gain_a * a_tiled + gain_b * b_tiled
              /
  lat_b   ↓  pretransform.encode
      ↑  input B

  mixed latent  ↓  pretransform.decode  →  output audio

Output duration = max(len_a, len_b). The shorter latent is np.tile-style
wrapped along the time axis to match the longer (identical convention to
.scodi). Negative gains are allowed (phase-invert that clip in latent space).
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


def tile_to(latents: torch.Tensor, target_t: int) -> torch.Tensor:
    """Tile (or trim) latents along the last (time) axis to exactly target_t.

    np.tile-style wrap-around with truncation; matches the .scodi convention.
    Latents shape: [B, C, T] — only the last dim is repeated.
    """
    T = latents.shape[-1]
    if T == target_t:
        return latents
    if T > target_t:
        return latents.narrow(-1, 0, target_t)
    reps = (target_t + T - 1) // T
    repeated = latents.repeat(1, 1, reps)
    return repeated.narrow(-1, 0, target_t)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stable Audio 3 latent mix of two audio clips")
    parser.add_argument("--model", default="medium", choices=VALID_MODELS)
    parser.add_argument("--input_a", required=True, help="audio file for clip A (most recent)")
    parser.add_argument("--input_b", required=True, help="audio file for clip B (next-most-recent)")
    parser.add_argument("--gain_a", type=float, default=0.5)
    parser.add_argument("--gain_b", type=float, default=0.5)
    parser.add_argument("--output", default="output.flac")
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

    print(f"Loading Stable Audio 3 model '{args.model}'...", flush=True)
    model = StableAudioModel.from_pretrained(args.model)
    print(f"VRAM after load: {vram_gb():.2f} GB", flush=True)

    ae = model.model.pretransform.model              # AudioAutoencoder
    pretransform = model.model.pretransform          # AutoencoderPretransform
    ae_dtype = next(ae.parameters()).dtype           # medium loads in fp16

    print(f"Loading clip A from '{args.input_a}' (gain={args.gain_a})", flush=True)
    wav_a, sr_a = torchaudio.load(args.input_a)
    print(f"Loading clip B from '{args.input_b}' (gain={args.gain_b})", flush=True)
    wav_b, sr_b = torchaudio.load(args.input_b)

    pp_a = ae.preprocess_audio_for_encoder(wav_a, in_sr=sr_a).to(device=model.device, dtype=ae_dtype)
    pp_b = ae.preprocess_audio_for_encoder(wav_b, in_sr=sr_b).to(device=model.device, dtype=ae_dtype)

    print("Encoding both clips...", flush=True)
    with torch.inference_mode():
        lat_a = pretransform.encode(pp_a)
        lat_b = pretransform.encode(pp_b)
        print(f"  lat_a shape: {tuple(lat_a.shape)}  lat_b shape: {tuple(lat_b.shape)}", flush=True)

        target_t = max(lat_a.shape[-1], lat_b.shape[-1])
        if lat_a.shape[-1] != target_t or lat_b.shape[-1] != target_t:
            print(f"Tiling shorter latent to T={target_t}...", flush=True)
        lat_a_t = tile_to(lat_a, target_t)
        lat_b_t = tile_to(lat_b, target_t)

        print(f"Mixing: {args.gain_a} * A + {args.gain_b} * B", flush=True)
        lat_mix = args.gain_a * lat_a_t + args.gain_b * lat_b_t

        print("Decoding mixed latent back to audio...", flush=True)
        audio_out = pretransform.decode(lat_mix)
    print(f"VRAM peak: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB", flush=True)

    sample_rate = model.model.sample_rate
    out = audio_out[0].to(torch.float32).cpu()
    peak = torch.max(torch.abs(out))
    if peak > 0:
        out = out / peak
    out = out.clamp(-1, 1).mul(32767).to(torch.int16)
    torchaudio.save(args.output, out, sample_rate)
    print(f"Saved audio to {args.output}", flush=True)


if __name__ == "__main__":
    main()
