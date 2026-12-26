#!/usr/bin/env python
"""FLUX.2 Klein 4B CLI and resident JSON worker for .simagine / .sedit."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback
from contextlib import nullcontext, redirect_stdout

# Required by deterministic cuBLAS kernels; set before CUDA is initialized.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
from PIL import Image
from transformers import Qwen3Config, Qwen3ForCausalLM

from klein_prompt_weight import parse_prompt_weight, weight_clean_prediction
from checkpoint_loader import iter_checkpoint, load_checkpoint, managed
from image_geometry import prepare_image
from klein_fast import FastKlein, completed_step_progress
from klein_frames import FrameKey

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
MODEL_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
MODEL_DIR = Path(__file__).parent / "klein-files"
WORKER_RESPONSE_PREFIX = "__SLUGBOT_FLUX_RESPONSE__"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offload", action="store_true", help="use CPU offload instead of GPU residency")
    parser.add_argument("--fast", action="store_true", help="experimental acceleration for resident Klein")
    parser.add_argument("--prompt")
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--init_image")
    parser.set_defaults(frame_size=None, frame_cache=None)  # Worker-only packed RGBA transport.
    parser.add_argument("--progress_file")
    parser.add_argument("--width", type=int, help="Output width (default: input width, or 512 for txt2img)")
    parser.add_argument("--height", type=int, help="Output height (default: input height, or 512 for txt2img)")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=-1)
    return parser


def validate_args(args):
    if type(args.fast) is not bool or (args.fast and args.offload):
        raise ValueError("--fast requires a resident Klein model")
    if args.frame_size is not None and (
        not args.fast or not args.init_image or not isinstance(args.frame_size, list)
        or len(args.frame_size) != 2 or any(type(n) is not int or n < 1 for n in args.frame_size)
    ):
        raise ValueError("frame_size requires a fast edit and two positive dimensions")
    if not isinstance(args.prompt, str) or not args.prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    parse_prompt_weight(args.prompt)
    for name in ("width", "height"):
        value = getattr(args, name)
        if value is None:
            continue
        if type(value) is not int or value < 16 or value % 16:
            raise ValueError(f"{name} must be a positive multiple of 16")
    if type(args.steps) is not int or args.steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(args.seed) is not int:
        raise ValueError("seed must be an integer")
    if args.frame_cache is not None and (
        args.frame_cache not in ("reuse", "last", "release") or args.frame_size is None or args.seed < 0
    ):
        raise ValueError("frame_cache requires a seeded raw frame and reuse, last or release")
    if args.guidance_scale != 1.0:
        raise ValueError("distilled Klein 4B requires --guidance 1")
    for name in ("output", "init_image", "progress_file"):
        value = getattr(args, name)
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{name} must be a nonempty path")
    if args.output is None:
        raise ValueError("output is required")


def require_finite(tensor, stage):
    if not torch.isfinite(tensor).all().item():
        raise RuntimeError(f"{stage} produced NaN or infinity; refusing to save an invalid image")


def load_pipeline(offload=False):
    torch.use_deterministic_algorithms(True)
    print(f"Loading {MODEL_ID}…", flush=True)
    device = torch.device("cpu" if offload else "cuda")

    def load_diffusers_component(model_class, subfolder):
        directory = MODEL_DIR / subfolder
        with init_empty_weights():
            model = model_class.from_config(model_class.load_config(str(directory)))
        # Upload per tensor; do not keep a second CPU model in resident mode.
        state = {
            key: value.to(device, non_blocking=False)
            for key, value in iter_checkpoint(directory / "diffusion_pytorch_model.safetensors")
        }
        model.load_state_dict(state, strict=True, assign=True)
        return model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    transformer = load_diffusers_component(Flux2Transformer2DModel, "transformer")
    vae = load_diffusers_component(AutoencoderKLFlux2, "vae")
    encoder_dir = MODEL_DIR / "text_encoder"
    index = json.loads((encoder_dir / "model.safetensors.index.json").read_text())
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        state.update(load_checkpoint(encoder_dir / shard))
    config = Qwen3Config.from_pretrained(str(encoder_dir), local_files_only=True)
    if managed():
        # Avoid a CPU round-trip through the Transformers checkpoint loader.
        with init_empty_weights():
            text_encoder = Qwen3ForCausalLM(config)
        if config.tie_word_embeddings:
            state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
        text_encoder.load_state_dict(state, strict=True, assign=True)
        text_encoder.tie_weights()
    else:
        text_encoder = Qwen3ForCausalLM.from_pretrained(
            None, config=config, state_dict=state, dtype=torch.bfloat16,
        )
    del state
    text_encoder.to(device).eval().requires_grad_(False)
    pipe = Flux2KleinPipeline.from_pretrained(
        str(MODEL_DIR), torch_dtype=torch.bfloat16, local_files_only=True,
        transformer=transformer, vae=vae, text_encoder=text_encoder,
    )
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    gc.collect()
    print(f"Klein loaded: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB in Python allocator", flush=True)
    return pipe


@torch.inference_mode()
def generate_image(args, pipe, fast=None):
    prompt, weight = parse_prompt_weight(args.prompt)
    seed = args.seed if args.seed >= 0 else int.from_bytes(os.urandom(4), "little")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    print(f"Klein seed: {seed}; clean-prediction weight: {weight:g}", flush=True)
    reference, output_size, (width, height) = prepare_image(
        args.init_image, args.width, args.height, frame_size=args.frame_size
    )

    step_checks = []

    def on_step_end(pipeline, step, timestep, callback_kwargs):
        if fast is None:
            require_finite(callback_kwargs["latents"], "denoiser")
        else:
            # Keep the checks on device until decode, avoiding a sync per step.
            step_checks.append(torch.isfinite(callback_kwargs["latents"]).all())
        if args.progress_file:
            Path(args.progress_file).write_text(f"`Klein: {step + 1}/{args.steps} steps`")
        return callback_kwargs

    try:
        # The normal path always uses the pipeline's native prompt encoding.
        original_encode = pipe.encode_prompt
        previous_encode = pipe.__dict__.get("encode_prompt")

        def checked_encode(*encode_args, **encode_kwargs):
            encoded = original_encode(*encode_args, **encode_kwargs)
            require_finite(encoded[0], "text encoder")
            return encoded

        pipe.encode_prompt = checked_encode
        # Check decoded pixels before Diffusers clamps them for display.
        original_decode = pipe.vae.decode

        def checked_decode(*decode_args, **decode_kwargs):
            decoded = original_decode(*decode_args, **decode_kwargs)
            require_finite(decoded[0], "VAE decoder")
            return decoded

        previous_decode = pipe.vae.__dict__.get("decode")
        pipe.vae.decode = checked_decode
        try:
            # The input path belongs to a unique clip directory. Only reuse
            # predictions under the same conditioning, geometry and schedule.
            frame_key = None
            if args.frame_cache and weight == 1.0:
                frame_key = FrameKey(args.init_image, prompt, seed, output_size, args.steps)
            execution = fast.activate(
                width, height, edit=reference is not None, frame_key=frame_key, last=args.frame_cache == "last"
            ) if fast else nullcontext()
            progress = completed_step_progress(pipe) if args.frame_size is not None else nullcontext()
            with execution, progress, weight_clean_prediction(pipe.scheduler, weight):
                conditioning = {"prompt_embeds": fast.embeddings(prompt)} if fast else {"prompt": prompt}
                result = pipe(
                    **conditioning, image=reference,
                    width=width, height=height,
                    num_inference_steps=args.steps, guidance_scale=1.0,
                    generator=generator, output_type="pt",
                    callback_on_step_end=on_step_end,
                )
        finally:
            if previous_encode is None:
                del pipe.encode_prompt
            else:
                pipe.encode_prompt = previous_encode
            if previous_decode is None:
                del pipe.vae.decode
            else:
                pipe.vae.decode = previous_decode
        if step_checks and not torch.stack(step_checks).all().item():
            raise RuntimeError("denoiser produced NaN or infinity; refusing to save an invalid image")
        require_finite(result.images, "output")
        if fast:
            # Crop and quantize before copying pixels off the GPU.
            w, h = output_size
            pixels = result.images[0, :, :h, :w].float().mul(255).round().byte()
            image = Image.fromarray(pixels.permute(1, 2, 0).contiguous().cpu().numpy())
            if args.frame_size is not None:
                Path(args.output).write_bytes(image.convert("RGBA").tobytes())
            else:
                image.save(args.output, compress_level=1)
        else:
            pixels = result.images[0].permute(1, 2, 0).float().cpu().numpy()
            image = Image.fromarray((pixels * 255).round().astype("uint8"))
            image.crop((0, 0, *output_size)).save(args.output)
    finally:
        if reference is not None:
            reference.close()
        if args.progress_file:
            Path(args.progress_file).unlink(missing_ok=True)


def run_request(args, pipe, fast):
    if args.frame_cache == "release":
        fast.frames = None
        return
    try:
        generate_image(args, pipe, fast)
        return
    except torch.cuda.OutOfMemoryError:
        if not args.frame_cache:
            raise
    # Retry only after the traceback and cached tensors have been released.
    print("Insufficient memory for frame reuse, retrying full edit", file=sys.stderr)
    fast.frames = None
    args.frame_cache = None
    torch.cuda.empty_cache()
    generate_image(args, pipe, fast)


def serve_worker(parser, offload=False):
    protocol_out = sys.stdout
    pipe = None
    fast = None
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("worker request must be a JSON object")
                args = parser.parse_args([])
                allowed = {"prompt", "output", "init_image", "progress_file", "width", "height", "steps", "guidance_scale", "seed", "fast", "frame_size", "frame_cache"}
                if request.keys() - allowed:
                    raise ValueError(f"unsupported Klein options: {sorted(request.keys() - allowed)}")
                vars(args).update(request)
                args.offload = offload
                validate_args(args)
                if pipe is None:
                    pipe = load_pipeline(offload)
                if args.fast and fast is None:
                    fast = FastKlein(pipe)
                elif not args.fast:
                    # Release graph buffers and cached prompts before regular edits.
                    fast = None
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                run_request(args, pipe, fast)
                if not fast:
                    gc.collect()
                if not fast or args.frame_cache in ("last", "release"):
                    torch.cuda.empty_cache()
                elapsed = time.perf_counter() - started
                label = "Klein fast" if fast else "Klein"
                print(f"{label} request: {elapsed:.2f}s; Python CUDA idle: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB; "
                      f"peak: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
                      + (f"; prompt cache hit: {fast.cache_hit}" if fast else ""), flush=True)
            response = {"ok": True}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(WORKER_RESPONSE_PREFIX + json.dumps(response), file=protocol_out, flush=True)
        if not response["ok"]:
            return  # Release all CUDA state after errors; Go restarts next request.


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.download_only:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=MODEL_DIR, allow_patterns=[
            "model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*",
            "transformer/*", "vae/*",
        ])
    elif args.worker:
        serve_worker(parser, args.offload)
    else:
        validate_args(args)
        pipe = load_pipeline(args.offload)
        generate_image(args, pipe, FastKlein(pipe) if args.fast else None)


if __name__ == "__main__":
    main()
