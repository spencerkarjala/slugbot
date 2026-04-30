#!/usr/bin/env python
"""
Encode two WAV files with CoDiCodec, average their continuous latents
(tiling the shorter to match the longer), and stream-decode one latent
timestep at a time to a stereo WAV.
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

TARGET_SR = 44100


def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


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


def tile_to(latents: np.ndarray, target_t: int) -> np.ndarray:
    t = int(latents.shape[0])
    if t >= target_t:
        return latents[:target_t]
    reps = (target_t + t - 1) // t
    tiled = np.tile(latents, (reps, 1, 1))
    return tiled[:target_t]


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine two WAVs via CoDiCodec latents")
    parser.add_argument("--input_a", required=True)
    parser.add_argument("--input_b", required=True)
    parser.add_argument("--output", required=True)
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

    work_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    os.makedirs(work_dir, exist_ok=True)
    a_44 = os.path.join(work_dir, "_codi_a_44100.wav")
    b_44 = os.path.join(work_dir, "_codi_b_44100.wav")

    print(f"Inputs: A={args.input_a} B={args.input_b}", flush=True)
    print(f"Output: {args.output}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)

    print("Resampling inputs to 44.1 kHz…", flush=True)
    write_progress(args.progress_file, "Resampling inputs to `44.1 kHz`…")
    path_a = ensure_44100(args.input_a, a_44)
    path_b = ensure_44100(args.input_b, b_44)

    print("Loading CoDiCodec…", flush=True)
    encdec = EncoderDecoder()

    print("Encoding input A…", flush=True)
    write_progress(args.progress_file, "Encoding input A…")
    with torch.inference_mode():
        lat_a = to_numpy(encdec.encode(path_a, discrete=False))
    print(f"  A latents shape: {np.asarray(lat_a).shape}", flush=True)
    print("Encoding input B…", flush=True)
    write_progress(args.progress_file, "Encoding input B…")
    with torch.inference_mode():
        lat_b = to_numpy(encdec.encode(path_b, discrete=False))
    print(f"  B latents shape: {np.asarray(lat_b).shape}", flush=True)

    lat_a = np.asarray(lat_a, dtype=np.float32)
    lat_b = np.asarray(lat_b, dtype=np.float32)
    if lat_a.ndim != 3 or lat_b.ndim != 3:
        raise ValueError(f"Unexpected latent shapes: {lat_a.shape}, {lat_b.shape}")

    target_t = max(int(lat_a.shape[0]), int(lat_b.shape[0]))
    print(f"Tiling shorter to T={target_t} and averaging…", flush=True)
    lat_a = tile_to(lat_a, target_t)
    lat_b = tile_to(lat_b, target_t)
    combined = (lat_a + lat_b).astype(np.float32, copy=False)
    print(f"Combined latents shape: {combined.shape}", flush=True)
    print(f"Streaming decode of {target_t} timesteps…", flush=True)

    try:
        encdec.reset()
    except Exception:
        pass

    t0 = time.perf_counter()
    log_every = max(1, target_t // 20)
    ext = os.path.splitext(args.output)[1].lower()
    subtype = "PCM_24" if ext == ".flac" else "FLOAT"
    with sf.SoundFile(args.output, mode="w", samplerate=TARGET_SR, channels=2, subtype=subtype) as out_f:
        for i in range(target_t):
            elapsed = max(1e-6, time.perf_counter() - t0)
            rate = elapsed / max(1, i + 1)
            eta = rate * max(0, target_t - (i + 1))
            write_progress(args.progress_file, f"Decoding chunk `{i+1}/{target_t}` (ETA `{eta:.0f}s`)…")
            if i == 0 or (i + 1) % log_every == 0 or i + 1 == target_t:
                print(f"  decode {i+1}/{target_t}  elapsed={elapsed:.1f}s  ETA={eta:.0f}s", flush=True)

            step_lat = torch.from_numpy(np.ascontiguousarray(combined[i], dtype=np.float32))
            with torch.inference_mode():
                wv = encdec.decode_next(step_lat, max_batch_size=1, preprocess_on_gpu=False)
            audio = to_samples_channels(wv)
            if audio.shape[1] == 1:
                audio = np.repeat(audio, 2, axis=1)
            elif audio.shape[1] > 2:
                audio = audio[:, :2]
            out_f.write(audio)
            del step_lat, wv, audio
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    for tmp in (a_44, b_44):
        if tmp not in (args.input_a, args.input_b) and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

    print(f"Saved audio to {args.output}", flush=True)


if __name__ == "__main__":
    main()
