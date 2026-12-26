#!/usr/bin/env python
"""
Generate FLUX.1-schnell images using local NF4 weights.

Loads the bnb-NF4 transformer (forge/comfy format), the FLUX VAE, CLIP-L,
and T5-XXL (fp8). All weights live in flux-files/. The normal CLI loads
components sequentially with per-block CPU offload for smaller GPUs.
--worker retains all components on the GPU across newline-delimited JSON
requests from the bot.

Usage:
  uv run generate_local.py --prompt "..." --output out.png
  uv run generate_local.py --prompt "..." --init_image in.png --strength 0.7
  uv run generate_local.py --worker
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
import traceback
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import TextIO

import numpy as np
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
from checkpoint_loader import load_checkpoint, managed
from nf4_loader import attach_block_offload, load_nf4_flux
from image_geometry import prepare_image

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FILES_DIR = Path(__file__).parent / "flux-files"
WORKER_RESPONSE_PREFIX = "__SLUGBOT_FLUX_RESPONSE__"
PROMPT_WEIGHT_SUFFIX = re.compile(
    r":\s*([+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan))\s*\Z",
    re.IGNORECASE,
)


def parse_prompt_weight(prompt: str) -> tuple[str, float]:
    match = PROMPT_WEIGHT_SUFFIX.search(prompt)
    if match is None:
        return prompt, 1.0
    weight = float(match.group(1))
    if not math.isfinite(weight):
        raise ValueError("whole-prompt weight must be finite")
    text = prompt[:match.start()].rstrip()
    if not text.strip():
        raise ValueError("prompt is empty after removing its weight")
    return text, weight


def denoise_with_prompt_weight(model, weight: float, **kwargs):
    if weight == 1.0:
        return denoise(model, **kwargs)
    if not math.isfinite(weight):
        raise ValueError("whole-prompt weight must be finite")

    # BFL's Euler loop calls the model once per step, then integrates its flow
    # with (t_next - t_current). Use those exact schedule values, including any
    # shifting/img2img truncation, rather than the model's rounded BF16 t_vec.
    sigmas = iter(kwargs["timesteps"][:-1])

    def weighted_prediction(**inputs):
        sigma = next(sigmas)
        if sigma <= 0:
            raise ValueError("whole-prompt weighting requires a positive current sigma")
        v = model(**inputs)
        x = inputs["img"].float()
        x0_weighted = weight * (x - sigma * v.float())
        v_weighted = (x - x0_weighted) / sigma
        return v_weighted.to(v.dtype)

    # Schnell uses a single conditional prediction (effective CFG=1); its
    # guidance argument is ignored. Leave the existing Euler update untouched.
    return denoise(weighted_prediction, **kwargs)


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


@contextmanager
def request_progress(path: str | None):
    original_stderr = sys.stderr
    if path:
        try:
            open(path, "w").close()
        except OSError:
            pass
        sys.stderr = ProgressWriter(original_stderr, path)
    try:
        yield
    finally:
        sys.stderr = original_stderr
        if path:
            try:
                os.remove(path)
            except OSError:
                pass


def _build_clip(weights_path: Path, dtype: torch.dtype):
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", max_length=77)
    config = CLIPTextConfig.from_pretrained("openai/clip-vit-large-patch14")
    model = CLIPTextModel(config)
    state = load_checkpoint(weights_path, convert=lambda key, source: dtype if source.is_floating_point else source)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=managed())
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


def require_finite(tensor: torch.Tensor, stage: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise RuntimeError(f"{stage} produced NaN or infinity; refusing to save an invalid image")


def save_image(decoded: torch.Tensor, output: str, output_size=None) -> None:
    # NumPy silently converts NaNs to zero in uint8 output, producing a black
    # PNG that looks like a successful generation. Fail before that conversion.
    require_finite(decoded, "VAE decoder")
    pixels = rearrange(decoded.clamp(-1, 1)[0], "c h w -> h w c").float().cpu().numpy()
    image = Image.fromarray(((pixels + 1.0) * 127.5).round().astype("uint8"))
    if output_size is not None:
        image = image.crop((0, 0, *output_size))
    image.save(output)


def encode_prompt(prompt: str, device: torch.device, models=None) -> dict[str, torch.Tensor]:
    """Run T5 + CLIP-L on GPU; T5 weights stay fp8, cast per matmul. Returns CPU embeddings."""
    if models is None:
        t = time.perf_counter()
        print("Loading T5-XXL (fp8 on GPU, per-matmul bf16 cast)…", flush=True)
        t5_model, t5_tok = _build_t5_gpu_fp8(FILES_DIR / "t5xxl_fp8_e4m3fn.safetensors", device)
        print(f"  [t5 build] {time.perf_counter() - t:.1f}s", flush=True)

        t = time.perf_counter()
        print("Loading CLIP-L (GPU)…", flush=True)
        clip_model, clip_tok = _build_clip(FILES_DIR / "clip_l.safetensors", torch.bfloat16)
        clip_model = clip_model.to(device)
        print(f"  [clip build+gpu] {time.perf_counter() - t:.1f}s", flush=True)
    else:
        t5_model, t5_tok = models.t5_model, models.t5_tok
        clip_model, clip_tok = models.clip_model, models.clip_tok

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
    require_finite(txt, "T5 text encoder")
    require_finite(vec, "CLIP text encoder")

    if models is None:
        del t5_model, clip_model
        _free()
    return {"txt": txt, "vec": vec}


def load_vae(device: torch.device) -> AutoEncoder:
    print("Loading VAE…", flush=True)
    config = configs["flux-schnell"]
    with torch.device("meta"):
        ae = AutoEncoder(config.ae_params)
    state = load_checkpoint(FILES_DIR / "ae.safetensors", convert=lambda key, dtype: torch.bfloat16)
    ae.load_state_dict(state, strict=False, assign=True)
    return ae.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)


def load_init_latent(
    image: Image.Image, device: torch.device, ae: AutoEncoder
) -> torch.Tensor:
    """Encode a prepared image through the VAE and pack it for the transformer."""
    arr = torch.from_numpy(np.array(image)).float() / 127.5 - 1.0
    tensor = arr.permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16)
    with torch.inference_mode():
        latent = ae.encode(tensor)
    require_finite(latent, "VAE encoder")
    # (B, 16, h/8, w/8) → (B, h/16 * w/16, 64) packed format flux expects
    return rearrange(latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)


class ResidentModels:
    """One set of quantized weights shared by txt2img and img2img requests."""

    def __init__(self, device: torch.device):
        self.device = device
        print("Loading resident FLUX models…", flush=True)
        self.t5_model, self.t5_tok = _build_t5_gpu_fp8(
            FILES_DIR / "t5xxl_fp8_e4m3fn.safetensors", device
        )
        self.clip_model, self.clip_tok = _build_clip(
            FILES_DIR / "clip_l.safetensors", torch.bfloat16
        )
        self.clip_model = self.clip_model.to(device)
        self.ae = load_vae(device)
        # Keep packed weights and their quantization state in the same mapping.
        self.transformer = load_nf4_flux(
            str(FILES_DIR / "transformer/bnb_nf4/flux1-schnell-bnb_nf4.safetensors"),
            configs["flux-schnell"].params,
            device=device if managed() else torch.device("cpu"),
        ).to(device).eval().requires_grad_(False)
        _free()
        print(f"FLUX Python CUDA allocations: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--prompt")
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--progress_file", default=None)
    parser.add_argument("--width", type=int, help="Output width (default: input width, or 512 for txt2img)")
    parser.add_argument("--height", type=int, help="Output height (default: input height, or 512 for txt2img)")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--init_image", default=None,
                        help="Optional init image path; if set, runs img2img.")
    parser.add_argument("--strength", type=float, default=0.75,
                        help="img2img strength (0=keep input, 1=full regen)")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not isinstance(args.prompt, str) or not args.prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    parse_prompt_weight(args.prompt)
    for name in ("width", "height", "steps"):
        value = getattr(args, name)
        if value is None and name in ("width", "height"):
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(args.seed) is not int:
        raise ValueError("seed must be an integer")
    for name in ("strength", "guidance_scale"):
        value = getattr(args, name)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    for name in ("output", "init_image", "progress_file"):
        value = getattr(args, name)
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{name} must be a nonempty path")
    if args.output is None:
        raise ValueError("output is required")


def generate_image(args: argparse.Namespace, models=None) -> None:
    prompt, prompt_weight = parse_prompt_weight(args.prompt)
    device = models.device if models is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seed = args.seed if args.seed >= 0 else int(torch.randint(0, 2**31 - 1, (1,)).item())
    print(f"Seed: {seed}", flush=True)

    is_img2img = args.init_image is not None
    print(f"Mode: {'img2img' if is_img2img else 'txt2img'}", flush=True)

    # Phase 1: encode text. The worker retains encoders; the CLI unloads them.
    t0 = time.perf_counter()
    embeds = encode_prompt(prompt, device, models)
    print(f"  [phase] encode: {time.perf_counter() - t0:.1f}s", flush=True)

    init_image, output_size, (width, height) = prepare_image(args.init_image, args.width, args.height)

    # Phase 2: encode the init image (img2img only). In CLI mode, release the
    # VAE before loading the transformer; workers reuse their resident VAE.
    init_packed = None
    if is_img2img:
        t0 = time.perf_counter()
        ae = models.ae if models is not None else load_vae(device)
        print("Encoding init image with VAE…", flush=True)
        try:
            init_packed = load_init_latent(init_image, device, ae)
        finally:
            init_image.close()
        del ae
        if models is None:
            _free()
        print(f"  [phase] vae load+encode: {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 3: reuse the resident transformer or load with CPU offload for CLI.
    t0 = time.perf_counter()
    if models is None:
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
    else:
        transformer = models.transformer
    print(f"  [phase] load transformer: {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 4: sampling.
    t0 = time.perf_counter()
    print(f"Sampling {width}x{height} @ {args.steps} steps…", flush=True)
    noise = get_noise(1, height, width, device=device, dtype=torch.bfloat16, seed=seed)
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
        latent = denoise_with_prompt_weight(
            transformer, prompt_weight,
            img=img, img_ids=img_ids,
            txt=txt, txt_ids=txt_ids,
            vec=vec,
            timesteps=active_ts,
            guidance=args.guidance_scale,
        )
    latent = unpack(latent.float(), height, width)
    require_finite(latent, "FLUX denoiser")

    del transformer
    if models is None:
        _free()
    print(f"  [phase] sample: {time.perf_counter() - t0:.1f}s", flush=True)

    # Phase 5: decode with the shared VAE, or load it again in CLI mode.
    t0 = time.perf_counter()
    ae = models.ae if models is not None else load_vae(device)
    with torch.inference_mode():
        x = ae.decode(latent.to(device, dtype=torch.bfloat16))
    del ae
    if models is None:
        _free()
    print(f"  [phase] vae decode: {time.perf_counter() - t0:.1f}s", flush=True)

    save_image(x, args.output, output_size)
    print(f"Saved: {args.output}", flush=True)
    if device.type == "cuda":
        print(f"FLUX generation peak: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB", flush=True)


def serve_worker(parser: argparse.ArgumentParser) -> None:
    protocol_out = sys.stdout
    models = None
    print("FLUX worker ready", file=sys.stderr, flush=True)
    for raw_request in sys.stdin:
        try:
            payload = json.loads(raw_request)
            if not isinstance(payload, dict):
                raise ValueError("request must be a JSON object")
            args = parser.parse_args([])
            for key, value in payload.items():
                if key == "worker" or key not in vars(args):
                    raise ValueError(f"unknown request field: {key}")
                setattr(args, key, value)
            validate_args(args)
            with request_progress(args.progress_file), redirect_stdout(sys.stderr):
                if models is None:
                    if not torch.cuda.is_available():
                        raise RuntimeError("resident FLUX worker requires CUDA")
                    models = ResidentModels(torch.device("cuda"))
                generate_image(args, models)
                # generate_image's locals have gone out of scope. Retain model
                # tensors while releasing temporary allocations for other jobs.
                _free()
                print(f"FLUX idle Python CUDA allocation: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB", flush=True)
            response = {"ok": True}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        print(WORKER_RESPONSE_PREFIX + json.dumps(response), file=protocol_out, flush=True)
        if not response["ok"]:
            # Exit after an error, including OOM, to release the entire CUDA
            # context. The bot starts a fresh worker on the next request.
            return


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.worker:
        serve_worker(parser)
        return
    validate_args(args)
    with request_progress(args.progress_file):
        generate_image(args)


if __name__ == "__main__":
    main()
