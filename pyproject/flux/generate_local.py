#!/usr/bin/env python
"""
Generate FLUX.1-schnell images using local NF4 weights.

Loads the bnb-NF4 transformer (forge/comfy format), the FLUX VAE, CLIP-L,
and T5-XXL (fp8). All weights live in flux-files/. Components are loaded
sequentially with per-block CPU offload on the transformer so we fit on a
~10 GB card.

Usage:
  uv run generate_local.py --prompt "..." --output out.png
  uv run generate_local.py --prompt "..." --init_image in.png --strength 0.7
"""
from __future__ import annotations

import argparse
import atexit
import gc
import os
import sys
import time
from pathlib import Path
from typing import TextIO

import numpy as np
import safetensors.torch as st
import torch
from einops import rearrange
from PIL import Image
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    CLIPTokenizer,
    T5Config,
    T5EncoderModel,
    T5Tokenizer,
)

from flux.modules.autoencoder import AutoEncoder
from flux.sampling import denoise, get_noise, get_schedule, unpack
from flux.util import configs

from fp8_loader import load_fp8_model
from nf4_loader import attach_block_offload, load_nf4_flux

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FILES_DIR = Path(__file__).parent / "flux-files"


class ProgressWriter:
    """Capture tqdm-style \\r progress and mirror to a file."""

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


def _setup_progress_file(path: str) -> None:
    try:
        open(path, "w").close()
    except Exception:
        pass

    def _cleanup():
        try:
            os.remove(path)
        except OSError:
            pass

    atexit.register(_cleanup)
    sys.stderr = ProgressWriter(sys.stderr, path)


def _build_clip(weights_path: Path, dtype: torch.dtype):
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", max_length=77)
    config = CLIPTextConfig.from_pretrained("openai/clip-vit-large-patch14")
    model = CLIPTextModel(config)
    state = st.load_file(str(weights_path))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  {weights_path.name}: {len(missing)} missing keys")
    if unexpected:
        print(f"  {weights_path.name}: {len(unexpected)} unexpected keys")
    return model.to(dtype).eval().requires_grad_(False), tok


def _build_t5_gpu_fp8(weights_path: Path, device: torch.device):
    """T5-XXL on GPU: weights kept as fp8 (~5GB), cast to bf16 per matmul."""
    tok = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl", max_length=256)
    config = T5Config.from_pretrained("google/t5-v1_1-xxl")
    model = load_fp8_model(T5EncoderModel, config, weights_path, device)
    return model, tok


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def encode_prompt(prompt: str, device: torch.device) -> dict[str, torch.Tensor]:
    """Run T5 + CLIP-L on GPU; T5 weights stay fp8, cast per matmul. Returns CPU embeddings."""
    t = time.perf_counter()
    print("Loading T5-XXL (fp8 on GPU, per-matmul bf16 cast)…", flush=True)
    t5_model, t5_tok = _build_t5_gpu_fp8(FILES_DIR / "t5xxl_fp8_e4m3fn.safetensors", device)
    print(f"  [t5 build] {time.perf_counter() - t:.1f}s", flush=True)

    t = time.perf_counter()
    print("Loading CLIP-L (GPU)…", flush=True)
    clip_model, clip_tok = _build_clip(FILES_DIR / "clip_l.safetensors", torch.bfloat16)
    clip_model = clip_model.to(device)
    print(f"  [clip build+gpu] {time.perf_counter() - t:.1f}s", flush=True)

    print("Encoding prompt…", flush=True)
    t5_enc = t5_tok(
        [prompt], padding="max_length", max_length=256,
        truncation=True, return_tensors="pt",
    )
    clip_enc = clip_tok(
        [prompt], padding="max_length", max_length=77,
        truncation=True, return_tensors="pt",
    )

    t = time.perf_counter()
    with torch.inference_mode():
        t5_out = t5_model(
            input_ids=t5_enc["input_ids"].to(device),
            attention_mask=None, output_hidden_states=False,
        )
    print(f"  [t5 forward] {time.perf_counter() - t:.1f}s", flush=True)

    t = time.perf_counter()
    with torch.inference_mode():
        clip_out = clip_model(
            input_ids=clip_enc["input_ids"].to(device),
            attention_mask=None, output_hidden_states=False,
        )
    print(f"  [clip forward] {time.perf_counter() - t:.1f}s", flush=True)

    txt = t5_out["last_hidden_state"].bfloat16().cpu()
    vec = clip_out["pooler_output"].bfloat16().cpu()

    del t5_model, clip_model
    _free()
    return {"txt": txt, "vec": vec}


def load_vae(device: torch.device) -> AutoEncoder:
    print("Loading VAE…", flush=True)
    config = configs["flux-schnell"]
    with torch.device("meta"):
        ae = AutoEncoder(config.ae_params)
    state = st.load_file(str(FILES_DIR / "ae.safetensors"))
    ae.load_state_dict(state, strict=False, assign=True)
    return ae.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)


def load_init_latent(
    path: str, width: int, height: int, device: torch.device, ae: AutoEncoder
) -> torch.Tensor:
    """Load init image, encode through VAE, return packed latent for the transformer."""
    img = Image.open(path).convert("RGB").resize((width, height), Image.LANCZOS)
    arr = torch.from_numpy(np.array(img)).float() / 127.5 - 1.0
    tensor = arr.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
    with torch.inference_mode():
        latent = ae.encode(tensor)
    # (B, 16, h/8, w/8) → (B, h/16 * w/16, 64) packed format flux expects
    return rearrange(latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--progress_file", default=None)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--init_image", default=None,
                        help="Optional init image path; if set, runs img2img.")
    parser.add_argument("--strength", type=float, default=0.75,
                        help="img2img strength (0=keep input, 1=full regen)")
    args = parser.parse_args()

    if args.progress_file:
        _setup_progress_file(args.progress_file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    seed = args.seed if args.seed >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
    print(f"Seed: {seed}", flush=True)

    is_img2img = args.init_image is not None
    print(f"Mode: {'img2img' if is_img2img else 'txt2img'}", flush=True)

    # Phase 1: text encoders → embeddings, then unload.
    t0 = time.perf_counter()
    embeds = encode_prompt(args.prompt, device)
    print(f"  [phase] encode: {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 2: encode init image through VAE (img2img only). VAE is freed
    # before the transformer loads so we don't compete for GPU during sampling.
    init_packed = None
    if is_img2img:
        t0 = time.perf_counter()
        ae = load_vae(device)
        print("Encoding init image with VAE…", flush=True)
        init_packed = load_init_latent(args.init_image, args.width, args.height, device, ae)
        del ae
        _free()
        print(f"  [phase] vae load+encode: {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 3: transformer with per-block CPU offload.
    t0 = time.perf_counter()
    print("Loading NF4 transformer (CPU)…", flush=True)
    config = configs["flux-schnell"]
    transformer = load_nf4_flux(
        str(FILES_DIR / "transformer/bnb_nf4/flux1-schnell-bnb_nf4.safetensors"),
        config.params,
        device=torch.device("cpu"),
    )
    print("Setting up per-block GPU offload…", flush=True)
    transformer = attach_block_offload(transformer, exec_device=device)
    _free()
    print(f"  [phase] load transformer: {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 4: sampling.
    t0 = time.perf_counter()
    print(f"Sampling {args.width}x{args.height} @ {args.steps} steps…", flush=True)
    noise = get_noise(1, args.height, args.width, device=device, dtype=torch.bfloat16, seed=seed)
    _, _, h, w = noise.shape
    noise_packed = rearrange(noise, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)

    img_ids = torch.zeros(h // 2, w // 2, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(h // 2)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(w // 2)[None, :]
    img_ids = img_ids.reshape(1, -1, 3).to(device)

    txt = embeds["txt"].to(device)
    vec = embeds["vec"].to(device)
    txt_ids = torch.zeros(1, txt.shape[1], 3, device=device)

    timesteps = get_schedule(args.steps, noise_packed.shape[1], shift=False)
    if is_img2img:
        # FLUX flow matching: x_t = (1-t)*x_0 + t*noise. Skip the first
        # (1-strength) portion of the schedule to keep more of the input.
        start_idx = max(0, min(args.steps, int(round(args.steps * (1.0 - args.strength)))))
        t_start = timesteps[start_idx]
        img = (1.0 - t_start) * init_packed + t_start * noise_packed
        active_ts = timesteps[start_idx:]
        print(f"  img2img: t_start={t_start:.3f}, denoising {len(active_ts) - 1} step(s)", flush=True)
    else:
        img = noise_packed
        active_ts = timesteps

    with torch.inference_mode():
        latent = denoise(
            transformer,
            img=img, img_ids=img_ids,
            txt=txt, txt_ids=txt_ids,
            vec=vec,
            timesteps=active_ts,
            guidance=args.guidance_scale,
        )
    latent = unpack(latent.float(), args.height, args.width)

    del transformer
    _free()
    print(f"  [phase] sample: {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 5: load VAE (again) for decode.
    t0 = time.perf_counter()
    ae = load_vae(device)
    with torch.inference_mode():
        x = ae.decode(latent.to(device, dtype=torch.bfloat16))
    del ae
    _free()
    print(f"  [phase] vae decode: {time.perf_counter() - t0:.1f}s", flush=True)

    x = x.clamp(-1, 1)
    x = rearrange(x[0], "c h w -> h w c").float().cpu().numpy()
    img_out = Image.fromarray(((x + 1.0) * 127.5).round().astype("uint8"))
    img_out.save(args.output)
    print(f"Saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
