#!/usr/bin/env python
"""CoDiCodec circuit-bending: encode ONE audio file to latents, decode it back
through a deliberately-mangled decode path, and stream the result to a stereo
FLAC.

CoDiCodec is a consistency/diffusion autoencoder. Its decode path exposes levers
a plain VAE wouldn't, and these modes lean on the ones that produce coherent
(musical) damage rather than noise:

  v1  feedback   Scale the autoregressive decoder's own past_spec each frame.
                 >1 self-excites (evolving drones); <1 forgets fast (gated).
  v2  hallucinate Ramp `time_prompt` (the noise injected onto the decoder's past
                 context) across the clip, so it dissolves from faithful into
                 dreaming. Optionally lock the ramp to a rhythm.
  v3  drive      Gain the continuous latents into the tanh(0.8*x) bottleneck.
                 >1 saturates toward the rails (codec-domain overdrive); <1
                 collapses toward a mean wash.
  v4  fsq        Corrupt the discrete FSQ codes before decode: a scalable random
                 code->code remap (--scramble) plus an optional constant index
                 shift. The remap is fixed for the whole clip, so repeated
                 patterns recolor consistently; corrupted codes still decode to
                 plausible-but-wrong sounds.

Each mode is a single-input round-trip; with default params it's a clean
round-trip so you can A/B against the unmodified codec.
"""
from __future__ import annotations

import argparse
import atexit
import math
import os
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from codicodec import EncoderDecoder
from codicodec.hparams_inference import sigma_rescale

TARGET_SR = 44100


def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def codes_to_cont_latent(encdec, codes: torch.Tensor) -> torch.Tensor:
    """Map dequantized FSQ codes back into the continuous latent the decoder's
    discrete=False path expects, i.e. the inverse of its internal
    `tanh(x*sigma_rescale)` + `dim2latents`. Lets us blend the (continuous) code
    vectors that discrete indices point to and decode the result normally."""
    dim = encdec.latents2dim(codes)
    dim = dim.clamp(-1.0 + 1e-4, 1.0 - 1e-4)  # keep atanh finite at the lattice rails
    return torch.atanh(dim) / sigma_rescale


def ensure_44100(input_wav: str, output_wav: str) -> str:
    info = sf.info(input_wav)
    if int(info.samplerate) == TARGET_SR:
        return input_wav
    data, sr = sf.read(input_wav, dtype="float32", always_2d=True)
    sr = int(sr)
    g = math.gcd(sr, TARGET_SR)
    up, down = TARGET_SR // g, sr // g
    out = resample_poly(data, up, down, axis=0).astype(np.float32, copy=False)
    sf.write(output_wav, out, TARGET_SR)
    return output_wav


def to_samples_channels(wv) -> np.ndarray:
    wv = to_numpy(wv)
    if wv.ndim == 1:
        return wv.reshape(-1, 1).astype(np.float32, copy=False)
    if wv.ndim == 2:
        a, b = int(wv.shape[0]), int(wv.shape[1])
        if a <= 8 and b > a:
            return wv.T.astype(np.float32, copy=False)
        if b <= 8 and a > b:
            return wv.astype(np.float32, copy=False)
        return wv.reshape(-1, 1).astype(np.float32, copy=False)
    return wv.reshape(-1, 1).astype(np.float32, copy=False)


def write_progress(path: str | None, msg: str) -> None:
    if not path:
        return
    try:
        with open(path, "w") as f:
            f.write(msg)
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CoDiCodec circuit-bending (single input)")
    p.add_argument("--mode", required=True, choices=["v1", "v2", "v3", "v4"])
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--progress_file", default=None)
    # v1 feedback
    p.add_argument("--gain", type=float, default=1.0,
                   help="v1: per-frame multiplier on the decoder's past_spec")
    # v2 hallucinate
    p.add_argument("--tp_start", type=float, default=0.0,
                   help="v2: time_prompt at the start of the clip")
    p.add_argument("--tp_end", type=float, default=1.0,
                   help="v2: time_prompt at the end of the clip")
    p.add_argument("--tp_period", type=int, default=0,
                   help="v2: if >0, oscillate time_prompt with this period (frames) "
                        "between tp_start and tp_end instead of a linear ramp")
    # v3 drive
    p.add_argument("--drive", type=float, default=1.0,
                   help="v3: latent gain into the tanh bottleneck")
    # v4 fsq
    p.add_argument("--scramble", type=float, default=0.0,
                   help="v4: randomly remap FSQ codes; 0 = clean, 1 = fully random. "
                        "Scales how far each code is moved from its original.")
    p.add_argument("--blend", type=float, default=1.0,
                   help="v4: dry/wet morph toward the scrambled codes; 0 = clean "
                        "reconstruction, 1 = fully scrambled, between = a timbral morph")
    p.add_argument("--seed", type=int, default=0,
                   help="v4: RNG seed for the scramble remap (change for a different map)")
    p.add_argument("--shift", type=int, default=0,
                   help="v4: add this (mod codebook size) to every FSQ index (0 = off)")
    return p.parse_args()


def make_writer(output: str):
    ext = os.path.splitext(output)[1].lower()
    subtype = "PCM_24" if ext == ".flac" else "FLOAT"
    out_f = sf.SoundFile(output, mode="w", samplerate=TARGET_SR, channels=2, subtype=subtype)

    def write_chunk(wv) -> None:
        audio = to_samples_channels(wv)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        out_f.write(audio)

    return out_f, write_chunk


def main() -> None:
    args = parse_args()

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

    work_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    os.makedirs(work_dir, exist_ok=True)
    in_44 = os.path.join(work_dir, "_codi2_in_44100.wav")

    print(f"Mode: {args.mode}  Input: {args.input}  Output: {args.output}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)

    write_progress(args.progress_file, "Resampling input to `44.1 kHz`…")
    path = ensure_44100(args.input, in_44)

    print("Loading CoDiCodec…", flush=True)
    encdec = EncoderDecoder()

    discrete = args.mode == "v4"
    write_progress(args.progress_file, "Encoding input…")
    print("Encoding input…", flush=True)
    with torch.inference_mode():
        lat = encdec.encode(path, discrete=discrete)
    if not torch.is_tensor(lat):
        lat = torch.as_tensor(to_numpy(lat))
    print(f"  latent shape: {tuple(lat.shape)}  dtype: {lat.dtype}", flush=True)

    # v3: drive the continuous latents into the tanh bottleneck before decode.
    if args.mode == "v3":
        lat = lat.to(torch.float32) * args.drive
        print(f"  applied drive x{args.drive}", flush=True)

    # v4: scramble the discrete codes, then blend the *dequantized* codes — which
    # are continuous, even though the indices aren't — between the original and
    # scrambled versions, and decode through the continuous path. One fixed
    # random remap is built for the whole clip (each code moved by an offset
    # whose spread scales with --scramble), so repeated patterns recolor
    # consistently. --blend is dry/wet: 0 = clean, 1 = fully scrambled.
    if args.mode == "v4":
        codebook_size = int(encdec.gen.fsq.codebook_size)
        idx = lat.to(torch.int64).cpu()
        idx_s = idx
        if args.scramble > 0.0:
            rng = np.random.default_rng(args.seed)
            sigma = args.scramble * codebook_size
            offsets = np.round(rng.normal(0.0, sigma, size=codebook_size)).astype(np.int64)
            table = torch.from_numpy((np.arange(codebook_size, dtype=np.int64) + offsets) % codebook_size)
            idx_s = table[idx]
            print(f"  built scramble remap (scramble={args.scramble}, seed={args.seed})", flush=True)
        if args.shift:
            idx_s = (idx_s + args.shift) % codebook_size
        fsq = encdec.gen.fsq
        lat_orig = codes_to_cont_latent(encdec, fsq.indexes_to_codes(idx))
        lat_scram = codes_to_cont_latent(encdec, fsq.indexes_to_codes(idx_s))
        lat = (1.0 - args.blend) * lat_orig + args.blend * lat_scram
        print(f"  fsq blend={args.blend}  continuous latent shape: {tuple(lat.shape)}", flush=True)

    target_t = int(lat.shape[0])
    if target_t < 1:
        raise ValueError(f"degenerate latent (T={target_t})")

    try:
        encdec.reset()
    except Exception:
        pass

    out_f, write_chunk = make_writer(args.output)
    t0 = time.perf_counter()
    log_every = max(1, target_t // 20)
    print(f"Streaming decode of {target_t} timesteps…", flush=True)
    try:
        for i in range(target_t):
            elapsed = max(1e-6, time.perf_counter() - t0)
            eta = (elapsed / max(1, i + 1)) * max(0, target_t - (i + 1))
            write_progress(args.progress_file, f"Decoding `{i+1}/{target_t}` (ETA `{eta:.0f}s`)…")
            if i == 0 or (i + 1) % log_every == 0 or i + 1 == target_t:
                print(f"  decode {i+1}/{target_t}  elapsed={elapsed:.1f}s  ETA={eta:.0f}s", flush=True)

            time_prompt = None
            step_lat = lat[i].contiguous()

            # v2: ramp (or oscillate) time_prompt across the clip.
            if args.mode == "v2":
                if args.tp_period > 0:
                    phase = 0.5 - 0.5 * math.cos(2 * math.pi * (i / args.tp_period))
                else:
                    phase = i / max(1, target_t - 1)
                time_prompt = args.tp_start + (args.tp_end - args.tp_start) * phase

            with torch.inference_mode():
                wv = encdec.decode_next(
                    step_lat,
                    time_prompt=time_prompt,
                    discrete=False,
                    max_batch_size=1,
                    preprocess_on_gpu=False,
                )
            write_chunk(wv)

            # v1: scale the decoder's own feedback state for the NEXT frame.
            if args.mode == "v1" and encdec.past_spec is not None and args.gain != 1.0:
                encdec.past_spec = encdec.past_spec * args.gain

            del step_lat, wv
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    finally:
        out_f.close()

    if in_44 != args.input and os.path.exists(in_44):
        try:
            os.remove(in_44)
        except OSError:
            pass

    print(f"Saved audio to {args.output}", flush=True)


if __name__ == "__main__":
    main()
