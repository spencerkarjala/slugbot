"""Feed-forward activation offsets or delta gains, scoped to one request."""

from contextlib import contextmanager
import math


def _offset_hook(offsets):
    def hook(_module, inputs):
        activations = inputs[0].clone()
        for neuron, offset in offsets:
            activations[..., neuron] += offset
        return (activations, *inputs[1:])

    return hook


def _delta_hook(offsets):
    neurons, gains = zip(*offsets)
    neurons = list(neurons)
    previous = None

    def hook(_module, inputs):
        nonlocal previous
        # Euler and ping-pong evaluate each layer once per denoising step;
        # CFG branches are batched, so each position keeps its own history.
        current = inputs[0][..., neurons].detach().clone()
        result = inputs
        if previous is not None:
            if current.shape != previous.shape:
                raise ValueError("activation shape changed between denoising steps")
            activations = inputs[0].clone()
            activations[..., neurons] = current + current.new_tensor(gains) * (current - previous)
            result = (activations, *inputs[1:])
        # Retain only selected channels, before this step's intervention.
        previous = current
        return result

    return hook


@contextmanager
def neuron_modifications(model, offsets, *, deltas=False):
    if not offsets:
        yield
        return

    layers = model.dit.model.transformer.layers
    grouped = {}
    seen = set()
    for entry in offsets:
        layer, neuron, offset = entry["layer"], entry["neuron"], entry["offset"]
        if type(layer) is not int or not 0 <= layer < len(layers):
            raise ValueError(f"invalid neuron-offset layer: {layer}")
        # FeedForward.ff = [GLU, Identity, output projection, Identity].
        projection = layers[layer].ff.ff[2]
        if type(neuron) is not int or not 0 <= neuron < projection.in_features:
            raise ValueError(f"invalid neuron {neuron} in layer {layer}")
        if not math.isfinite(offset):
            raise ValueError("neuron offset must be finite")
        if deltas and not -1 <= offset <= 1:
            raise ValueError("neuron delta gain must be between -1 and 1")
        if (layer, neuron) in seen:
            raise ValueError(f"duplicate neuron {neuron} in layer {layer}")
        seen.add((layer, neuron))
        grouped.setdefault(layer, []).append((neuron, offset))

    handles = []
    try:
        for layer, values in grouped.items():
            projection = layers[layer].ff.ff[2]
            hook = _delta_hook(values) if deltas else _offset_hook(values)
            handles.append(projection.register_forward_pre_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()
