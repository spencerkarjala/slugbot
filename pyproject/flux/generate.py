#!/usr/bin/env python
"""
Generate images using Black Forest Labs' Flux models.

This follows the low-VRAM recipe from test.py (fp16 + sequential CPU offload,
attention slicing, VAE slicing + tiling) while keeping the existing CLI
interface for txt2img and img2img.

Usage:
  uv run generate.py --prompt "a cat wearing a top hat" --output output.png
  uv run generate.py --prompt "make it a painting" --init_image input.png --output output.png
"""
import atexit
import os
import sys
from typing import TextIO

import argparse
import torch
from PIL import Image
from diffusers import FluxImg2ImgPipeline, FluxPipeline

# Reduce fragmentation in PyTorch allocator
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


class ProgressWriter:
    """
    Wraps a stream to capture tqdm-style progress bars (which use '\r')
    and write the latest line to a file on each carriage return.
    """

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


def setup_progress_file(progress_file: str) -> None:
    """Set up progress file tracking and cleanup."""
    try:
        open(progress_file, "w").close()
    except Exception:
        pass

    def _cleanup():
        try:
            os.remove(progress_file)
        except OSError:
            pass

    atexit.register(_cleanup)
    sys.stderr = ProgressWriter(sys.stderr, progress_file)


def get_device() -> torch.device:
    """Select the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def create_pipeline(pipeline_cls, hf_token: str | None):
    """
    Build a Flux pipeline following the VRAM-friendly order from test.py:
    1) fp16 weights, 2) sequential CPU offload, 3) attention slicing,
    4) VAE slicing, 5) VAE tiling.
    """
    pipe = pipeline_cls.from_pretrained(
        "black-forest-labs/FLUX.1-schnell",
        torch_dtype=torch.float16,
        token=hf_token,
    )
    pipe.enable_sequential_cpu_offload()
    pipe.enable_attention_slicing()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


def generate_txt2img(
    prompt: str,
    output: str,
    width: int = 512,
    height: int = 512,
    steps: int = 4,
    guidance_scale: float = 0.0,
    seed: int = -1,
    max_sequence_length: int = 256,
) -> None:
    """Generate image from text prompt using Flux with low-VRAM settings."""
    device = get_device()
    print(f"Using device: {device}", flush=True)

    if seed < 0:
        seed = torch.randint(0, 2**31 - 1, (1,)).item()
    print(f"Using seed: {seed}", flush=True)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    hf_token = os.environ.get("HF_TOKEN")

    print("Loading Flux.1-schnell pipeline (fp16 + CPU offload)...", flush=True)
    pipe = create_pipeline(FluxPipeline, hf_token)

    print(f"Generating {width}x{height} image with {steps} steps...", flush=True)
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            max_sequence_length=max_sequence_length,
            generator=generator,
        )

    image = result.images[0]
    image.save(output)
    print(f"Saved image to {output}", flush=True)

    del pipe
    if device.type == "cuda":
        torch.cuda.empty_cache()


def generate_img2img(
    prompt: str,
    init_image: str,
    output: str,
    strength: float = 0.75,
    width: int = 512,
    height: int = 512,
    steps: int = 4,
    guidance_scale: float = 0.0,
    seed: int = -1,
    max_sequence_length: int = 256,
) -> None:
    """Generate image from text prompt and input image using Flux with low-VRAM settings."""
    device = get_device()
    print(f"Using device: {device}", flush=True)

    if seed < 0:
        seed = torch.randint(0, 2**31 - 1, (1,)).item()
    print(f"Using seed: {seed}", flush=True)

    generator = torch.Generator(device="cpu").manual_seed(seed)

    print(f"Loading input image from {init_image}...", flush=True)
    input_img = Image.open(init_image).convert("RGB")
    input_img = input_img.resize((width, height), Image.LANCZOS)

    hf_token = os.environ.get("HF_TOKEN")
    print("Loading Flux.1-schnell img2img pipeline (fp16 + CPU offload)...", flush=True)
    pipe = create_pipeline(FluxImg2ImgPipeline, hf_token)

    print(f"Generating {width}x{height} image with {steps} steps, strength={strength}...", flush=True)
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            image=input_img,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            max_sequence_length=max_sequence_length,
            generator=generator,
        )

    image = result.images[0]
    image.save(output)
    print(f"Saved image to {output}", flush=True)

    del pipe
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate images with Flux")
    parser.add_argument("--prompt", required=True, help="Text prompt for image generation")
    parser.add_argument("--output", default="output.png", help="Output PNG file path")
    parser.add_argument("--progress_file", help="File to write progress output to")
    parser.add_argument("--init_image", help="Path to input image for img2img mode")
    parser.add_argument("--strength", type=float, default=0.75, help="Img2img strength")
    parser.add_argument("--width", type=int, default=512, help="Output width")
    parser.add_argument("--height", type=int, default=512, help="Output height")
    parser.add_argument("--steps", type=int, default=4, help="Number of inference steps")
    parser.add_argument("--guidance_scale", type=float, default=0.0, help="CFG scale")
    parser.add_argument("--seed", type=int, default=-1, help="RNG seed (-1 for random)")
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=256,
        help="Max sequence length for the prompt (matches test.py default of 256)",
    )

    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        parser.print_help()
        return

    args = parser.parse_args()

    if args.progress_file:
        setup_progress_file(args.progress_file)

    if args.init_image:
        generate_img2img(
            prompt=args.prompt,
            init_image=args.init_image,
            output=args.output,
            strength=args.strength,
            width=args.width,
            height=args.height,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            max_sequence_length=args.max_sequence_length,
        )
    else:
        generate_txt2img(
            prompt=args.prompt,
            output=args.output,
            width=args.width,
            height=args.height,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
            max_sequence_length=args.max_sequence_length,
        )


if __name__ == "__main__":
    main()
