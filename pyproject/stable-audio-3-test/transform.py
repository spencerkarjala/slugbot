#!/usr/bin/env python
"""Stable Audio 3 sandbox: audio2audio transform with envelope-shaped init noise.

Same pipeline as the production `.saudio3` audio2audio path (encode init audio,
add init noise at --amount, denoise toward the prompt, decode), but the init
noise tensor gets shaped by an envelope follower applied to the input audio.

Knobs:
  --envelope F  [-1..1]  -1 → noise concentrated AWAY from peaks (loud parts
                              stay close to input; quiet parts get reinvented)
                         0  → uniform noise (vanilla audio2audio)
                         +1 → noise concentrated AT peaks (loud parts vary;
                              quiet parts stay close)
  --amount F    [0..1]   init noise level (== .saudio3's --amount). Default 0.45.
  --strength F           cfg_scale. Default 3.
  --seed N               RNG seed (also seeds the noise we build). Default random.
  --renormalize          if set, divide shape by sqrt(mean(shape²)) so total
                         noise std stays 1.0. Off by default → raw shape
                         (literal reading of --envelope: shape(t) = env_norm(t)
                         at +1, 1.0 everywhere at 0, 1 - env_norm(t) at -1).

The fork's model.generate() takes our pre-built noise tensor via custom_noise=
(see upstream/stable_audio_3/model.py — SLUGBOT FORK marker). The production
.saudio3 path uses a separate upstream copy and is untouched.
"""
import gc

# Python 3.12.x has a known segfault in deduce_unreachable when collecting
# cycles touched by PyTorch/CUDA extensions. This is a one-shot subprocess —
# refcounting handles all real cleanup; the OS reclaims the rest on exit.
gc.disable()

import argparse
import atexit
import math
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

# Fixed envelope-follower time constants (per the spec). Worth exposing as
# flags later if 8/100 doesn't feel right by ear.
ATTACK_MS = 8.0
DECAY_MS = 100.0


def vram_gb() -> float:
    return torch.cuda.memory_allocated() / 1024**3


def envelope_follow(x: np.ndarray, fs: int, attack_ms: float, decay_ms: float) -> np.ndarray:
    """Asymmetric per-sample envelope follower.

    Standard fast-attack / slow-release one-pole:
        coeff = attack if |input| > env else decay
        env   = coeff * env + (1 - coeff) * |input|

    Input x is expected pre-rectified and clipped to [0, 1].
    """
    attack = math.exp(-1.0 / (0.001 * attack_ms * fs))
    decay = math.exp(-1.0 / (0.001 * decay_ms * fs))
    env = np.zeros_like(x, dtype=np.float64)
    e = 0.0
    for i in range(x.shape[0]):
        xi = x[i]
        c = attack if xi > e else decay
        e = c * e + (1.0 - c) * xi
        env[i] = e
    return env


def build_noise_shape(env_audio: np.ndarray, downsampling_ratio: int,
                      latent_sample_size: int, envelope: float,
                      renormalize: bool) -> np.ndarray:
    """Convert an audio-rate envelope into a per-latent-frame shape vector.

    Block-averages the envelope over `downsampling_ratio` audio samples per
    latent frame (using only as many full blocks as the envelope provides),
    peak-normalizes to [0, 1], applies the lerp shape function over the input
    region only, leaves any extra latent frames (padding beyond the input
    audio) at shape=1.0 (default-strength noise), then optionally renormalizes
    so global RMS = 1.0.
    """
    # How many latent frames does our input audio cover?
    n_full_blocks = env_audio.shape[0] // downsampling_ratio
    input_latent_frames = min(n_full_blocks, latent_sample_size)
    if input_latent_frames < 1:
        # Input is shorter than one latent frame — fall back to flat.
        return np.ones(latent_sample_size, dtype=np.float32)

    # Block-average envelope down to the input's latent frames.
    used = input_latent_frames * downsampling_ratio
    env_blocks = env_audio[:used].reshape(input_latent_frames, downsampling_ratio).mean(axis=1)

    # Peak-normalize to [0, 1]. Tiny epsilon guards against an all-silent clip.
    peak = max(float(env_blocks.max()), 1e-8)
    env_norm = (env_blocks / peak).astype(np.float64)

    # Shape function: lerp between (1, env_norm) for p>=0, (1, 1-env_norm) for p<0.
    p = float(envelope)
    if p >= 0:
        shape_input = (1.0 - p) * 1.0 + p * env_norm
    else:
        shape_input = (1.0 + p) * 1.0 + (-p) * (1.0 - env_norm)

    # Pad to full latent_sample_size with 1.0 (default noise) for any region
    # beyond the input audio. Output is truncated to input duration anyway,
    # but we still need correctly-shaped noise for sampling.
    shape = np.ones(latent_sample_size, dtype=np.float64)
    shape[:input_latent_frames] = shape_input

    if renormalize:
        rms = math.sqrt(float((shape ** 2).mean()))
        if rms > 0:
            shape = shape / rms

    return shape.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stable Audio 3 audio2audio with envelope-shaped init noise")
    parser.add_argument("--model", default="medium", choices=VALID_MODELS)
    parser.add_argument("--input", required=True,
                        help="source audio file (envelope is computed from this; also used as init_audio)")
    parser.add_argument("--prompt", action="append", required=True,
                        help="text prompt to guide generation")
    parser.add_argument("--negative_prompt", default=None, help="optional negative prompt")
    parser.add_argument("--output", default="output.flac")
    parser.add_argument("--envelope", type=float, default=0.0,
                        help="[-1..1] envelope mode: -1 = noise away from peaks, "
                             "0 = uniform (vanilla a2a), +1 = noise at peaks")
    parser.add_argument("--amount", type=float, default=0.45,
                        help="[0..1] init noise level (== .saudio3 --amount)")
    parser.add_argument("--strength", type=float, default=3.0,
                        help="cfg_scale (== .saudio3 --strength)")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--renormalize", action="store_true",
                        help="rescale shape so global noise std stays 1.0 "
                             "(decouples --envelope from --amount)")
    parser.add_argument("--steps", type=int, default=8, help="diffusion steps (tuned default)")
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

    # Load the source audio. Pass it through verbatim as init_audio (the model
    # handles its own resampling), and separately resample to the model's
    # sample rate for envelope computation so shape blocks align with the
    # AE's downsampling.
    print(f"Loading source audio from '{args.input}'", flush=True)
    waveform, in_sr = torchaudio.load(args.input)
    in_duration = waveform.shape[-1] / in_sr
    print(f"  input: shape={tuple(waveform.shape)} sr={in_sr} duration={in_duration:.2f}s", flush=True)

    model_sr = model.model.sample_rate
    if in_sr != model_sr:
        wf_for_env = torchaudio.functional.resample(waveform, in_sr, model_sr)
    else:
        wf_for_env = waveform

    # Stereo → mono via max(|L|, |R|); clip to [0, 1] (>1 magnitudes happen
    # with 32-bit float inputs and would inflate the envelope).
    x = wf_for_env.abs().clamp_(max=1.0).numpy()
    if x.ndim == 2:
        x = x.max(axis=0)

    # Figure out latent_sample_size the same way model.generate() does, so the
    # noise tensor we build matches what the sampler expects. We call the same
    # private helpers generate() does internally.
    conditioning, _neg_cond = model._build_conditioning_dicts(
        args.prompt, args.negative_prompt, in_duration, 1
    )
    sample_size_default = 5292032  # the upstream default; .saudio3 overrides per-length
    audio_sample_size = model._adapt_sample_size(conditioning, sample_size_default, 6.0)
    ds = model.model.pretransform.downsampling_ratio
    latent_sample_size = audio_sample_size // ds
    print(f"  audio_sample_size={audio_sample_size}  latent_sample_size={latent_sample_size}  "
          f"downsampling_ratio={ds}", flush=True)

    print(f"Computing envelope (attack={ATTACK_MS}ms decay={DECAY_MS}ms fs={model_sr})...", flush=True)
    env_audio = envelope_follow(x, fs=model_sr, attack_ms=ATTACK_MS, decay_ms=DECAY_MS)

    print(f"Building noise shape (envelope={args.envelope} renormalize={args.renormalize})...", flush=True)
    shape_np = build_noise_shape(env_audio, ds, latent_sample_size, args.envelope, args.renormalize)
    print(f"  shape stats: min={shape_np.min():.3f} max={shape_np.max():.3f} "
          f"mean={shape_np.mean():.3f} std={shape_np.std():.3f}", flush=True)

    # Build the seeded init noise on CPU then move to device. Using a local
    # generator so we don't disturb global RNG state before model.generate
    # gets to set its own seed.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    io_channels = model.model.io_channels
    noise = torch.randn([1, io_channels, latent_sample_size], generator=gen)
    shape_t = torch.from_numpy(shape_np)                      # [latent_sample_size]
    noise = noise * shape_t                                   # broadcasts over batch + channel

    # Match the fp16 weights the medium model is loaded in.
    ae_dtype = next(model.model.model.parameters()).dtype
    noise = noise.to(dtype=ae_dtype)

    print(
        f"Generating {in_duration:.2f}s audio with {args.steps} steps, "
        f"cfg_scale={args.strength}, amount={args.amount}...",
        flush=True,
    )
    audio = model.generate(
        prompt=args.prompt[0] if len(args.prompt) == 1 else args.prompt,
        negative_prompt=args.negative_prompt,
        duration=in_duration,
        steps=args.steps,
        cfg_scale=args.strength,
        seed=seed,
        sample_size=sample_size_default,
        init_audio=(in_sr, waveform),
        init_noise_level=args.amount,
        custom_noise=noise,
    )
    print(f"VRAM peak: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB", flush=True)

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
