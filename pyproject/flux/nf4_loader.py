"""
Load BFL Flux models from bitsandbytes-NF4 packed safetensors files
(InvokeAI / silveroxides / lllyasviel / forge format).

Adapted from https://github.com/comfyanonymous/ComfyUI_bitsandbytes_NF4 — the
ComfyUI runtime is stripped out so this can be used standalone with the BFL
flux package.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import bitsandbytes as bnb
from bitsandbytes.nn.modules import Params4bit

from flux.model import Flux, FluxParams
from checkpoint_loader import load_checkpoint


class Linear4Bit(nn.Module):
    """Drop-in replacement for nn.Linear that loads bnb-NF4 prequantized weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        quant_type: str = "nf4",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quant_type = quant_type
        self.dummy = nn.Parameter(
            torch.empty(1, device=device, dtype=dtype or torch.bfloat16)
        )
        self.weight = None
        self.bias = None

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        weight_key = prefix + "weight"
        bias_key = prefix + "bias"
        meta_keys = {
            k[len(weight_key) + 1 :]
            for k in state_dict.keys()
            if k.startswith(weight_key + ".")
        }

        if any("bitsandbytes" in k for k in meta_keys):
            quant_meta = {k: state_dict[weight_key + "." + k] for k in meta_keys}
            self.weight = Params4bit.from_prequantized(
                data=state_dict[weight_key],
                quantized_stats=quant_meta,
                requires_grad=False,
                device=self.dummy.device,
                module=self,
            )
            if bias_key in state_dict:
                self.bias = nn.Parameter(state_dict[bias_key].to(self.dummy))
            for k in (weight_key, bias_key, *(weight_key + "." + m for m in meta_keys)):
                state_dict.pop(k, None)
            if hasattr(self, "dummy"):
                del self.dummy
            return

        # Fallback: not prequantized.
        if weight_key in state_dict:
            self.weight = Params4bit(
                state_dict[weight_key].to(self.dummy),
                requires_grad=False,
                compress_statistics=True,
                quant_type=self.quant_type,
                quant_storage=torch.uint8,
                module=self,
            )
            state_dict.pop(weight_key, None)
        if bias_key in state_dict:
            self.bias = nn.Parameter(state_dict[bias_key].to(self.dummy))
            state_dict.pop(bias_key, None)
        if hasattr(self, "dummy"):
            del self.dummy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bias is not None and self.bias.dtype != x.dtype:
            self.bias.data = self.bias.data.to(x.dtype)
        return bnb.matmul_4bit(x, self.weight.t(), bias=self.bias, quant_state=self.weight.quant_state)


def _swap_linears(module: nn.Module, device, dtype) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            replacement = Linear4Bit(
                in_features=child.in_features,
                out_features=child.out_features,
                bias=child.bias is not None,
                device=device,
                dtype=dtype,
                quant_type="nf4",
            )
            setattr(module, name, replacement)
        else:
            _swap_linears(child, device, dtype)


def load_nf4_flux(checkpoint_path: str, params: FluxParams, device) -> Flux:
    """Build a Flux model with NF4 linears and load prequantized weights from disk."""
    with torch.device("meta"):
        model = Flux(params)

    _swap_linears(model, device=device, dtype=torch.bfloat16)
    model = model.to_empty(device=device)
    for p in model.parameters():
        if p.is_floating_point() and p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)

    state_dict = load_checkpoint(checkpoint_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing:
        print(f"NF4 load: {len(missing)} missing keys (sample: {missing[:3]})")
    if unexpected:
        print(f"NF4 load: {len(unexpected)} unexpected keys (sample: {unexpected[:3]})")

    # Move non-NF4 params to GPU (load_state_dict assigned CPU tensors for them).
    target = torch.device(device)
    for module in model.modules():
        if isinstance(module, Linear4Bit):
            continue
        for name, param in module.named_parameters(recurse=False):
            if param.device != target:
                param.data = param.data.to(target, dtype=torch.bfloat16)
        for name, buf in module.named_buffers(recurse=False):
            if buf.device != target:
                module._buffers[name] = buf.to(target)

    return model


def attach_block_offload(model: Flux, exec_device: torch.device) -> Flux:
    """Move transformer blocks to CPU; stream each to GPU per forward call.

    Saves ~6 GB of VRAM during inference. Cost: per-block CPU↔GPU transfers
    each timestep. Small head/embed layers stay on `exec_device`.
    """
    cpu = torch.device("cpu")

    # Keep small layers resident on GPU; offload only the heavy block stacks.
    resident_layers = ("img_in", "time_in", "vector_in", "txt_in", "pe_embedder", "final_layer")
    for name in resident_layers:
        getattr(model, name).to(exec_device)

    for block in list(model.double_blocks) + list(model.single_blocks):
        block.to(cpu)

        def _pre_hook(m, _inp, _kwargs=None, dev=exec_device):
            m.to(dev, non_blocking=True)

        def _post_hook(m, _inp, _out, _cpu=cpu):
            m.to(_cpu, non_blocking=True)

        block.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        block.register_forward_hook(_post_hook)

    return model
