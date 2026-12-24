"""Local MiniMax H3 text-to-video CLI and resident Slugbot worker."""

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import sys
import tarfile
import tempfile
import traceback
import urllib.request

MODELS = Path(__file__).resolve().parents[2] / "models" / "minimax-h3"
COMFY_REV = "25c0ed2844592eb4cf4a49513dd3822c0d4991e5"
COMFY_SHA256 = "b1d127cb62fa12c799a9401eba55dd1b5cacf9b23ceb82879ca08576807a38cf"
COMFY_DIR = MODELS / f"ComfyUI-{COMFY_REV}"
WEIGHTS_REV = "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"
DENOISER = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
ENCODER = "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
DECODER = "vae/minimax_h3_video_vae_fp16.safetensors"
PREFIX = "__SLUGBOT_H3_RESPONSE__"
FPS = 24


def download():
    from huggingface_hub import snapshot_download

    MODELS.mkdir(parents=True, exist_ok=True)
    if not COMFY_DIR.is_dir():
        url = f"https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/{COMFY_REV}"
        with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
            archive = Path(tmp) / "comfy.tar.gz"
            with urllib.request.urlopen(url, timeout=120) as src, archive.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            with archive.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != COMFY_SHA256:
                    raise ValueError("ComfyUI archive checksum mismatch")
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            (Path(tmp) / COMFY_DIR.name).rename(COMFY_DIR)
    snapshot_download("Comfy-Org/MiniMax-H3", revision=WEIGHTS_REV, local_dir=MODELS,
                      allow_patterns=[DENOISER, ENCODER, DECODER])


@dataclass
class Request:
    prompt: str
    output: str
    length: int = 5
    width: int = 832
    height: int = 480
    steps: int = 20
    seed: int = -1
    progress_file: str | None = None

    def __post_init__(self):
        if not self.prompt.strip() or not self.output:
            raise ValueError("prompt and output are required")
        if not 1 <= self.length <= 15 or not 1 <= self.steps <= 10000 or self.seed < -1:
            raise ValueError("invalid length, steps or seed")
        if (any(x % 32 or not 32 <= x <= 1344 for x in (self.width, self.height))
                or self.width * self.height > 1344 * 768):
            raise ValueError("invalid H3 dimensions")
        if self.seed == -1:
            self.seed = secrets.randbits(63)

    def progress(self, text):
        if self.progress_file:
            Path(self.progress_file).write_text(f"`MiniMax H3: {text}`")


def encode(req, frames):
    import av
    import torch

    # H3 rounds up to its 17k+5 grid. Keep exactly the requested duration.
    count = req.length * FPS
    if len(frames) < count or tuple(frames.shape[1:3]) != (req.height, req.width):
        raise ValueError(f"Unexpected H3 video shape {frames.shape}")
    output = Path(req.output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "video.mp4"
        with av.open(str(path), "w", options={"movflags": "+faststart"}) as container:
            stream = container.add_stream("libx264", rate=FPS)
            stream.codec_context.width, stream.codec_context.height = req.width, req.height
            stream.codec_context.pix_fmt = "yuv420p"
            for frame in frames[:count]:
                rgb = frame[..., :3].cpu().float()
                if not torch.isfinite(rgb).all():
                    raise ValueError("H3 returned invalid pixels")
                pixels = rgb.clamp(0, 1).mul(255).round().byte().numpy()
                container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
            container.mux(stream.encode())
        path.replace(output)


class H3:
    def __init__(self):
        if not COMFY_DIR.is_dir() or not all((MODELS / f).is_file() for f in (DENOISER, ENCODER, DECODER)):
            raise RuntimeError("Run generate.py --download-only to install MiniMax H3")
        sys.path.insert(0, str(COMFY_DIR))
        from comfy.cli_args import args

        args.disable_pinned_memory = True
        import torch
        import comfy.sd
        import comfy.utils

        with torch.inference_mode():
            self.clip = comfy.sd.load_clip(ckpt_paths=[str(MODELS / ENCODER)],
                                           clip_type=comfy.sd.CLIPType.MINIMAX)
            self.model = comfy.sd.load_diffusion_model(str(MODELS / DENOISER))
            state, metadata = comfy.utils.load_torch_file(str(MODELS / DECODER), return_metadata=True)
            self.vae = comfy.sd.VAE(sd=state, metadata=metadata)
            self.vae.throw_exception_if_invalid()

    def generate(self, req):
        import torch
        import comfy.utils
        from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV
        from comfy_extras.nodes_custom_sampler import (
            BasicGuider, BasicScheduler, KSamplerSelect, RandomNoise, SamplerCustomAdvanced,
        )

        with torch.inference_mode():
            req.progress("Encoding prompt")
            cond = self.clip.encode_from_tokens_scheduled(self.clip.tokenize(req.prompt, images=[]))
            latent = EmptyMiniMaxH3LatentAV.execute(req.width, req.height, req.length * FPS)[0]
            guider = BasicGuider.execute(self.model, cond)[0]
            noise = RandomNoise.execute(req.seed)[0]
            sampler = KSamplerSelect.execute("res_multistep")[0]
            sigmas = BasicScheduler.execute(self.model, "simple", req.steps, 1.0)[0]
            req.progress("Sampling")
            comfy.utils.set_progress_bar_global_hook(
                lambda step, total, preview, **kw: req.progress(f"{step}/{total} steps")
            )
            try:
                samples = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
            finally:
                comfy.utils.set_progress_bar_global_hook(None)

            req.progress("Decoding video")
            # H3 uses a joint latent. Only the video component goes to the VAE.
            video = samples["samples"].unbind()[0]
            frames = self.vae.decode(video).flatten(0, 1)
            req.progress("Encoding MP4")
            encode(req, frames)


def serve_worker():
    model = None
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                req = Request(**json.loads(line))
                if model is None:
                    req.progress("Loading model")
                    model = H3()
                model.generate(req)
        except Exception as exc:
            traceback.print_exc()
            # Full traceback goes to the worker log. Discord has a message limit.
            message = f"{type(exc).__name__}: {exc}"[:800]
            print(PREFIX + json.dumps({"ok": False, "error": message}), flush=True)
            return
        print(PREFIX + json.dumps({"ok": True}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download-only", action="store_true")
    mode.add_argument("--worker", action="store_true")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--output", default="video.mp4")
    parser.add_argument("--progress_file")
    for field in ("length", "steps", "seed", "width", "height"):
        parser.add_argument("--" + field, type=int, default=getattr(Request, field))
    args = vars(parser.parse_args())
    if args.pop("download_only"):
        download()
    elif args.pop("worker"):
        serve_worker()
    else:
        req = Request(**args)
        H3().generate(req)


if __name__ == "__main__":
    main()
