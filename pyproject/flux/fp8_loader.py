"""
Load T5 with fp8 weights resident on GPU; cast to bf16 per matmul.

Ampere GPUs (3000-series) can *store* fp8 but not *compute* on it, so each
linear layer casts its weight to bf16 on the fly. Compared to upcasting the
whole model once at load time this keeps GPU memory at fp8 size (~5 GB for
T5-XXL instead of ~10 GB).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from checkpoint_loader import iter_checkpoint


class Fp8Linear(nn.Module):
    """Drop-in for nn.Linear: weight stored as fp8_e4m3fn, cast to bf16 per call."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn, device=device),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, dtype=torch.bfloat16, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # T5's DenseGatedActDense pre-casts inputs to match weight dtype, which
        # for us would be fp8 (and Ampere can't compute on fp8). Cast back.
        if x.dtype == torch.float8_e4m3fn:
            x = x.to(torch.bfloat16)
        w = self.weight.to(torch.bfloat16)
        return torch.nn.functional.linear(x, w, self.bias)


def _swap_linears_fp8(module: nn.Module, device) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            replacement = Fp8Linear(
                in_features=child.in_features,
                out_features=child.out_features,
                bias=child.bias is not None,
                device=device,
            )
            setattr(module, name, replacement)
        else:
            _swap_linears_fp8(child, device)


def _patch_t5_dtype_coercion() -> None:
    """T5's FFN forwards cast activations to match `self.wo.weight.dtype`.
    That's done for int8-quantized weights (where activations should stay
    int8/fp16). With our fp8 weight, the cast saturates large bf16 activations
    to NaN. Our Fp8Linear handles fp8→bf16 internally, so just remove the cast."""
    import transformers.models.t5.modeling_t5 as t5

    def gated_forward(self, hidden_states):
        hidden_gelu = self.act(self.wi_0(hidden_states))
        hidden_linear = self.wi_1(hidden_states)
        hidden_states = hidden_gelu * hidden_linear
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.wo(hidden_states)
        return hidden_states

    def regular_forward(self, hidden_states):
        hidden_states = self.wi(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.wo(hidden_states)
        return hidden_states

    t5.T5DenseGatedActDense.forward = gated_forward
    t5.T5DenseActDense.forward = regular_forward


def load_fp8_model(model_class, config, weights_path, device) -> nn.Module:
    """Build `model_class(config)` with fp8 Linear weights on `device`,
    everything else (embeddings, norms) cast to bf16. Reads the fp8
    safetensors file with uncached reads and temporary per-tensor CPU buffers."""
    if model_class.__name__ == "T5EncoderModel":
        _patch_t5_dtype_coercion()

    with torch.device("meta"):
        model = model_class(config)

    _swap_linears_fp8(model, device="meta")

    fp8_keys = set()
    for name, mod in model.named_modules():
        if isinstance(mod, Fp8Linear):
            fp8_keys.add(f"{name}.weight" if name else "weight")

    target = torch.device(device)

    final_state: dict[str, torch.Tensor] = {}
    def storage_dtype(key, dtype):
        return dtype if key in fp8_keys else torch.bfloat16

    for k, value in iter_checkpoint(weights_path, convert=storage_dtype):
        v = value.to(target, non_blocking=False)
        # A damaged FP8 checkpoint can contain NaNs that poison every prompt.
        # Check once at load time, before the worker retains these weights.
        if not torch.isfinite(v.float()).all().item():
            raise ValueError(
                f"Non-finite weights in {weights_path.name}: {k}. "
                "The direct checkpoint read or transfer failed validation."
            )
        if k in fp8_keys:
            final_state[k] = v  # leave fp8
        else:
            final_state[k] = v.to(torch.bfloat16)

    missing, unexpected = model.load_state_dict(final_state, strict=False, assign=True)
    if missing:
        print(f"  fp8 load: {len(missing)} missing keys (sample: {missing[:3]})")
    if unexpected:
        print(f"  fp8 load: {len(unexpected)} unexpected keys (sample: {unexpected[:3]})")

    return model.eval().requires_grad_(False)
