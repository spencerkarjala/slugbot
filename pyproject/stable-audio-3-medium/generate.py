#!/usr/bin/env python
"""Stable Audio 3 Medium runner.

The normal CLI performs one generation and exits. ``--worker`` instead accepts
one JSON request per stdin line and keeps the most recently loaded model in
VRAM between requests.

Usage:
  uv run generate.py --prompt "128 BPM tech house" --output out.flac
  uv run generate.py --worker
"""

import argparse
from contextlib import contextmanager, redirect_stdout
import gc
import json
import os
import sys
import traceback
from typing import Iterator, TextIO

# Python 3.12.x has a known segfault in deduce_unreachable when collecting
# cycles touched by PyTorch/CUDA extensions. Request-local tensors are released
# by refcounting; the worker owns its CUDA context and borrows managed weights.
gc.disable()

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torchaudio
from stable_audio_3 import StableAudioModel
from neuron_offsets import neuron_modifications


VALID_MODELS = (
    "medium",
    "medium-base",
    "small-music",
    "small-music-base",
    "small-sfx",
    "small-sfx-base",
)

WORKER_RESPONSE_PREFIX = "__SLUGBOT_SA3_RESPONSE__"


class ProgressWriter:
    """Wrap a stream and copy tqdm-style progress lines into a file."""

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
def request_progress(fname: str | None) -> Iterator[None]:
    """Install and remove a request-scoped progress writer."""
    original_stderr = sys.stderr
    if fname:
        try:
            open(fname, "w").close()
        except Exception:
            pass
        sys.stderr = ProgressWriter(original_stderr, fname)
    try:
        yield
    finally:
        sys.stderr = original_stderr
        if fname:
            try:
                os.remove(fname)
            except OSError:
                pass


def vram_gb() -> float:
    return torch.cuda.memory_allocated() / 1024**3


def build_multi_conditioning(model, prompts, duration, device):
    """Encode and concatenate multiple cross-attention prompt embeddings."""
    if not prompts:
        return None
    base = None
    embs, masks = [], []
    for prompt in prompts:
        ct = model.model.conditioner(
            [{"prompt": prompt, "seconds_total": duration}], device
        )
        if base is None:
            base = ct
        emb, mask = ct["prompt"]
        embs.append(emb)
        masks.append(mask)
    out = dict(base)
    out["prompt"] = (torch.cat(embs, dim=1), torch.cat(masks, dim=1))
    return out


def pad_prompt_to(ct, target_len):
    """Pad a conditioning dict's cross-attention sequence to target_len."""
    emb, mask = ct["prompt"]
    cur = emb.shape[1]
    if cur >= target_len:
        return ct
    pad = target_len - cur
    emb = torch.nn.functional.pad(emb, (0, 0, 0, pad))
    mask = torch.nn.functional.pad(mask, (0, pad))
    out = dict(ct)
    out["prompt"] = (emb, mask)
    return out


def load_model(model_name: str):
    print(f"Loading Stable Audio 3 model '{model_name}'...", flush=True)
    if os.environ.get("SLUGBOT_WEIGHT_STORE") == "1" and torch.cuda.is_available():
        from shared_weights import bind_audio
        from stable_audio_3.factory import create_diffusion_cond_from_config
        from stable_audio_3.loading_utils import copy_state_dict, load_file
        from stable_audio_3.model_configs import all_models

        config_path, checkpoint = all_models[model_name].resolve()
        with open(config_path) as f:
            config = json.load(f)
        net = create_diffusion_cond_from_config(config)
        bind_audio(net, lambda: copy_state_dict(net, load_file(checkpoint)))
        net.use_lora = False
        net.lora_names = []
        model = StableAudioModel(net, config, "cuda", True)
    else:
        model = StableAudioModel.from_pretrained(model_name)
    print(f"Python CUDA allocations after load: {vram_gb():.2f} GB", flush=True)
    return model


def generate_audio(args: argparse.Namespace, model) -> None:
    """Run one request with an already-loaded model and save its output."""
    with neuron_modifications(model, args.neuron_offsets, deltas=args.neuron_deltas):
        _generate_audio(args, model)


def _generate_audio(args: argparse.Namespace, model) -> None:
    seed = args.seed
    if seed < -1:
        raise ValueError("Seed must be >= -1")
    if seed == -1:
        seed = int(np.random.randint(0, 2**31 - 1))
    print(f"Using seed: {seed}", flush=True)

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

    prompts = args.prompt
    neg_prompts = args.negative_prompt or []
    print(
        f"Generating {args.length}s audio with {args.steps} steps, "
        f"cfg_scale={args.cfg_scale}, {len(prompts)} prompt(s) / "
        f"{len(neg_prompts)} negative(s)...",
        flush=True,
    )

    # The upstream default silently caps generation at 120 seconds. Add enough
    # headroom that the requested duration remains the actual ceiling.
    sr = model.model.sample_rate
    sample_size = int((args.length + 30.0) * sr)
    common = dict(
        duration=args.length,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        apg_scale=args.apg_scale,
        seed=seed,
        sample_size=sample_size,
        init_audio=init_audio,
        init_noise_level=args.init_noise_level,
        inpaint_audio=inpaint_audio,
        inpaint_mask_start_seconds=args.inpaint_start,
        inpaint_mask_end_seconds=args.inpaint_end,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if len(prompts) > 1 or len(neg_prompts) > 1:
        device = model.device
        pos_ct = build_multi_conditioning(model, prompts, args.length, device)
        neg_ct = build_multi_conditioning(model, neg_prompts, args.length, device)
        if neg_ct is not None:
            target_len = max(
                pos_ct["prompt"][0].shape[1], neg_ct["prompt"][0].shape[1]
            )
            pos_ct = pad_prompt_to(pos_ct, target_len)
            neg_ct = pad_prompt_to(neg_ct, target_len)
        print(
            f"  multi-prompt cross-attn seq len: {pos_ct['prompt'][0].shape[1]}",
            flush=True,
        )
        audio = model.generate(
            conditioning_tensors=pos_ct,
            negative_conditioning_tensors=neg_ct,
            **common,
        )
    else:
        audio = model.generate(
            prompt=prompts[0],
            negative_prompt=(neg_prompts[0] if neg_prompts else None),
            **common,
        )

    if torch.cuda.is_available():
        print(
            "Python CUDA allocation peak during generation: "
            f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB",
            flush=True,
        )

    sample_rate = model.model.sample_rate
    out = audio[0].to(torch.float32).cpu()
    peak = torch.max(torch.abs(out))
    if peak > 0:
        out = out / peak
    out = out.clamp(-1, 1).mul(32767).to(torch.int16)
    torchaudio.save(args.output, out, sample_rate)
    print(f"Saved audio to {args.output}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stable Audio 3 medium runner")
    parser.add_argument(
        "--worker", action="store_true", help="read newline-delimited JSON requests"
    )
    parser.add_argument("--model", default="medium", choices=VALID_MODELS)
    parser.add_argument(
        "--prompt", action="append", help="positive prompt; repeat for multiple"
    )
    parser.add_argument(
        "--negative_prompt",
        action="append",
        default=None,
        help="negative prompt; repeat for multiple",
    )
    parser.add_argument("--output", default="output.flac")
    parser.add_argument("--length", type=float, default=30.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=7.0)
    parser.add_argument("--apg_scale", type=float, default=1.0)
    parser.add_argument("--init_noise_level", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--init_audio", default=None)
    parser.add_argument("--inpaint_audio", default=None)
    parser.add_argument("--inpaint_start", type=float, default=None)
    parser.add_argument("--inpaint_end", type=float, default=None)
    parser.add_argument("--progress_file", default=None)
    parser.add_argument("--neuron_offsets", type=json.loads, default=None)
    parser.add_argument("--neuron_deltas", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.prompt:
        raise ValueError("at least one prompt is required")


def args_from_request(
    parser: argparse.ArgumentParser, payload: dict
) -> argparse.Namespace:
    args = parser.parse_args([])
    for key, value in payload.items():
        if not hasattr(args, key) or key == "worker":
            raise ValueError(f"unknown worker request field: {key}")
        setattr(args, key, value)
    validate_args(args)
    return args


def emit_worker_response(stream: TextIO, ok: bool, error: str = "") -> None:
    response = json.dumps({"ok": ok, "error": error}, separators=(",", ":"))
    stream.write(WORKER_RESPONSE_PREFIX + response + "\n")
    stream.flush()


def serve_worker(parser: argparse.ArgumentParser) -> None:
    """Serve requests serially while retaining one model in VRAM."""
    protocol_out = sys.stdout
    loaded_model = None
    loaded_model_name = None

    print("Stable Audio 3 worker ready", file=sys.stderr, flush=True)
    for raw_request in sys.stdin:
        try:
            payload = json.loads(raw_request)
            args = args_from_request(parser, payload)
            with redirect_stdout(sys.stderr), request_progress(args.progress_file):
                if loaded_model is None:
                    loaded_model = load_model(args.model)
                    loaded_model_name = args.model
                elif loaded_model_name != args.model:
                    raise RuntimeError(
                        f"worker has {loaded_model_name!r} loaded, received {args.model!r}"
                    )
                generate_audio(args, loaded_model)

            # Release request-local allocator cache while retaining model
            # allocations. Other GPU processes can use all remaining VRAM.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            emit_worker_response(protocol_out, True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            emit_worker_response(
                protocol_out, False, f"{type(exc).__name__}: {exc}"
            )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.worker:
        serve_worker(parser)
        return

    validate_args(args)
    with request_progress(args.progress_file):
        model = load_model(args.model)
        generate_audio(args, model)


if __name__ == "__main__":
    main()
