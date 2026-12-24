"""Reuse stable regions of one full Klein edit across nearby animation frames."""

from contextlib import contextmanager
from typing import NamedTuple

import torch
from diffusers.models.transformers import transformer_flux2


class FrameKey(NamedTuple):
    path: str
    prompt: str
    seed: int
    size: tuple[int, int]
    steps: int


def changed_patches(anchor, current, shape):
    """Include the neighboring 16px patches so moving edges have context."""
    delta = (anchor.float() - current.float()).square().mean(-1).sqrt().view(1, *shape)
    # Small encoder fluctuations extend outside the moving object's footprint.
    # Keep the strongest change even for a very small motion.
    threshold = delta.amax().clamp(max=0.12)
    active = torch.nn.functional.max_pool2d(delta, 3, stride=1, padding=1) >= threshold
    # A lighting change can affect most of the frame below the motion
    # threshold. In that case refresh everything together.
    active |= (delta >= 0.06).float().mean() > 0.5
    return active.flatten().nonzero().flatten()


class FrameCache:
    """Store K/V and predicted velocities for each step of a full frame.

    Partial edits always read from the last full frame. Never feed an
    approximation back into the cache or carry errors along a long clip.
    """

    def __init__(self, key, shape):
        self.key = key
        self.shape = shape
        self.reference = None
        self.layers = []
        self.outputs = []
        self.updated = None

    @contextmanager
    def activate(self, transformer):
        # The worker is serial. Intercept attention after Q/K normalization
        # and rotation, keeping the original coordinates and full key set.
        native = transformer_flux2.dispatch_attention_fn
        forward = transformer.forward
        previous = transformer.__dict__.get("forward")
        layer = step = 0
        positions = images = None

        def attention(query, key, value, **kwargs):
            nonlocal layer
            if positions is None:
                # Values can be views into the much larger fused QKV+MLP tensor.
                self.layers.append((key.contiguous(), value.contiguous()))
            else:
                old_key, old_value = self.layers[layer]
                key = old_key.index_copy(1, positions, key)
                value = old_value.index_copy(1, positions, value)
            layer += 1
            return native(query, key, value, **kwargs)

        def denoise(**kwargs):
            nonlocal step, positions, images
            x = kwargs["hidden_states"]
            count = self.shape[0] * self.shape[1]
            if step == 0:
                # Klein concatenates noisy image tokens followed by the source.
                reference = x[:, count:]
                changed = None if self.reference is None else changed_patches(self.reference, reference, self.shape)
                # Larger moves can change the composition outside the mask.
                if changed is None or not 0 < changed.numel() <= count // 4:
                    self.layers.clear()
                    self.outputs.clear()
                    self.reference = reference.clone()
                    self.updated = count
                else:
                    self.updated = changed.numel()
                    images = torch.cat((changed, changed + count))
                    # Keep the prompt prefix active; all other text keys and
                    # values still participate in every attention operation.
                    text = torch.arange(32, device=x.device)
                    positions = torch.cat((text, images + kwargs["encoder_hidden_states"].shape[1]))

            if images is None:
                result = forward(**kwargs)[0]
                self.outputs.append(result)
            else:
                kwargs["encoder_hidden_states"] = kwargs["encoder_hidden_states"][:, :32]
                kwargs["txt_ids"] = kwargs["txt_ids"][..., :32, :]
                kwargs["hidden_states"] = x.index_select(1, images)
                kwargs["img_ids"] = kwargs["img_ids"].index_select(-2, images)
                edited = forward(**kwargs)[0]
                result = self.outputs[step].index_copy(1, images, edited)
            step += 1
            return (result,)

        try:
            transformer_flux2.dispatch_attention_fn = attention
            transformer.forward = denoise
            yield
        finally:
            transformer_flux2.dispatch_attention_fn = native
            if previous is None:
                del transformer.forward
            else:
                transformer.forward = previous
