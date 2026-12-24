"""Opt-in accelerations for text-only requests on the resident Klein worker."""
from collections import OrderedDict
from contextlib import contextmanager
import sys

import torch


def encode_prompt(pipe, prompt):
    # Diffusers reads Qwen hidden states 9, 18 and 27. Use the backbone to
    # bypass the LM head. Transformers substitutes the normalized last state
    # in hidden_states, so omit final normalization when stopping at layer 27.
    body = pipe.text_encoder.model
    layers, norm = body.layers, body.norm
    try:
        body.layers = layers[:27]
        body.norm = torch.nn.Identity()
        return pipe._get_qwen3_prompt_embeds(
            text_encoder=body, tokenizer=pipe.tokenizer, prompt=prompt,
            hidden_states_layers=(9, 18, 27), device=pipe._execution_device,
        )
    finally:
        body.layers, body.norm = layers, norm


class DenoiserGraph:
    """Capture a single default-size denoiser step, independent of seed and scheduler."""

    def __init__(self, forward):
        self.forward = forward
        self.graph = None
        self.warmups = 0
        self.disabled = False

    def __call__(self, **kwargs):
        # Never reuse a captured graph with different non-tensor options.
        if (self.disabled or kwargs.get("joint_attention_kwargs") is not None
                or kwargs.get("guidance") is not None or kwargs.get("return_dict") is not False):
            return self.forward(**kwargs)
        tensors = {k: v for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
        if kwargs.keys() - tensors.keys() - {"guidance", "joint_attention_kwargs", "return_dict"}:
            return self.forward(**kwargs)
        if self.graph is None:
            if self.warmups < 2:
                # Warm up on real steps rather than doing extra inference.
                self.warmups += 1
                return self.forward(**kwargs)
            try:
                graph = torch.cuda.CUDAGraph()
                inputs = {k: v.clone() for k, v in tensors.items()}
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    output = self.forward(**(kwargs | inputs))[0]
            except RuntimeError as exc:
                self.disabled = True
                print(f"Klein CUDA graph unavailable, using eager denoising: {exc}", file=sys.stderr)
                return self.forward(**kwargs)
            self.graph, self.inputs, self.output = graph, inputs, output
        else:
            if tensors.keys() != self.inputs.keys() or any(
                (v.shape, v.dtype, v.device) != (self.inputs[k].shape, self.inputs[k].dtype, self.inputs[k].device)
                for k, v in tensors.items()
            ):
                return self.forward(**kwargs)
            for k, value in tensors.items():
                self.inputs[k].copy_(value)
        self.graph.replay()
        return (self.output.clone(),)


class FastKlein:
    def __init__(self, pipe):
        self.pipe = pipe
        self.prompts = OrderedDict()
        self.denoiser = DenoiserGraph(pipe.transformer.forward)
        self.stream = None
        self.cache_hit = False

    def embeddings(self, prompt):
        self.cache_hit = prompt in self.prompts
        if not self.cache_hit:
            self.prompts[prompt] = encode_prompt(self.pipe, prompt)
            # A 512-token BF16 embedding costs 7.5 MiB. Bound GPU use across prompts.
            if len(self.prompts) > 4:
                self.prompts.popitem(last=False)
        self.prompts.move_to_end(prompt)
        return self.prompts[prompt]

    @contextmanager
    def activate(self, width, height):
        # The owner runs requests serially. Restore the shared transformer even
        # on failure, and never capture an arbitrary size or an edit.
        if (width, height) != (512, 512) or self.pipe._execution_device.type != "cuda":
            yield
            return
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        previous = torch.cuda.current_stream()
        self.stream.wait_stream(previous)
        transformer = self.pipe.transformer
        original = transformer.__dict__.get("forward")
        try:
            with torch.cuda.stream(self.stream):
                transformer.forward = self.denoiser
                yield
        finally:
            if original is None:
                del transformer.forward
            else:
                transformer.forward = original
            previous.wait_stream(self.stream)
