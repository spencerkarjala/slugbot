"""Opt-in acceleration for generation and editing on the resident Klein worker."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import SimpleQueue
import sys
from types import SimpleNamespace

import torch
from diffusers.models.transformers import transformer_flux2
from klein_frames import FrameCache


_display = ThreadPoolExecutor(max_workers=1, thread_name_prefix="klein-progress")


@contextmanager
def completed_step_progress(pipe):
    """Display completed CUDA steps without synchronizing the inference thread."""
    original = pipe.progress_bar
    previous = pipe.__dict__.get("progress_bar")

    @contextmanager
    def progress_bar(total):
        events = SimpleQueue()

        def display():
            with original(total=total) as bar:
                while (event := events.get()) is not None:
                    event.synchronize()
                    bar.update()

        def update():
            # Record on the pipeline's current stream, after the scheduler step.
            event = torch.cuda.Event(blocking=True)
            event.record()
            events.put(event)

        _display.submit(display)
        try:
            yield SimpleNamespace(update=update)
        finally:
            events.put(None)

    pipe.progress_bar = progress_bar
    try:
        yield
    finally:
        if previous is None:
            del pipe.progress_bar
        else:
            pipe.progress_bar = previous


class KleinRotary:
    """Use one kernel for Klein's BF16 rotary embedding when Triton is available."""

    def __init__(self):
        self.native = transformer_flux2.apply_rotary_emb
        try:
            from klein_rope import rotate
            self.rotate = rotate
        except ImportError:
            self.rotate = None

    def __call__(self, x, freqs_cis, use_real=True, use_real_unbind_dim=-1, sequence_dim=2):
        if (self.rotate is not None and use_real and use_real_unbind_dim == -1 and sequence_dim == 1
                and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
                and x.ndim == 4 and x.shape[0] == 1 and x.shape[2:] == (24, 128)
                and isinstance(freqs_cis, tuple) and len(freqs_cis) == 2
                and all(t.shape == (x.shape[1], 128) and t.dtype == torch.float32
                        and t.device == x.device and t.is_contiguous() for t in freqs_cis)):
            try:
                return self.rotate(x, *freqs_cis)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                # The optional local compiler or CUDA toolchain can be unavailable.
                self.rotate = None
                print(f"Using native Klein rotary embeddings: {exc}", file=sys.stderr)
        return self.native(x, freqs_cis, use_real, use_real_unbind_dim, sequence_dim)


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
    """Capture one denoiser step and refresh all inputs, including each frame's reference latents."""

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
        self.rotary = KleinRotary()
        self.prompts = OrderedDict()
        self.denoiser = None
        self.graph_key = None
        self.stream = None
        self.cache_hit = False
        self.frames = None

    def prepare_frames(self, width, height, key, last):
        if self.frames is not None and self.frames.key != key:
            self.frames = None
        if key is None or last or self.frames is not None:
            return
        # One BF16 key and value for 25 blocks per step, including 512
        # prompt tokens. Leave room for the VAE and live activations.
        tokens = 512 + 2 * (width // 16) * (height // 16)
        required = tokens * 3072 * 2 * 2 * 25 * key.steps
        if required > 3 * 1024**3:
            return
        free, _ = torch.cuda.mem_get_info()
        available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if required + 1536 * 1024**2 <= available:
            self.frames = FrameCache(key, (height // 16, width // 16))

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
    def activate(self, width, height, *, edit=False, frame_key=None, last=False):
        # Edits append reference tokens to the denoiser input. Keep only one
        # graph resident, even if every user supplies a different canvas.
        key = (width, height, edit, frame_key is not None)
        if key != self.graph_key:
            self.denoiser = None
            self.graph_key = key
        # Diffusers rescales references above 1 MP. Avoid holding a large
        # graph pool alongside the VAE and full-resolution output latents.
        supported = width * height <= 1024 * 1024 if edit else (width, height) == (512, 512)
        if not supported or self.pipe._execution_device.type != "cuda":
            self.frames = None
            yield
            return
        self.prepare_frames(width, height, frame_key, last)
        if self.frames is None and self.denoiser is None:
            self.denoiser = DenoiserGraph(self.pipe.transformer.forward)
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        previous = torch.cuda.current_stream()
        self.stream.wait_stream(previous)
        transformer = self.pipe.transformer
        original = transformer.__dict__.get("forward")
        # This worker serves one request at a time. Scope the Diffusers
        # override to fast inference, including warmup and graph capture.
        native = transformer_flux2.apply_rotary_emb
        try:
            with torch.cuda.stream(self.stream):
                transformer_flux2.apply_rotary_emb = self.rotary
                if self.frames is not None:
                    with self.frames.activate(transformer):
                        yield
                else:
                    transformer.forward = self.denoiser
                    yield
        finally:
            transformer_flux2.apply_rotary_emb = native
            if self.frames is None:
                if original is None:
                    del transformer.forward
                else:
                    transformer.forward = original
            previous.wait_stream(self.stream)
            if self.frames is not None:
                print(f"Klein updated {self.frames.updated}/{width * height // 256} patches", file=sys.stderr)
                if last:
                    self.frames = None
