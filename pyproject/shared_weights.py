"""Borrow Slugbot's GPU allocations for the lifetime of one inference process."""
import atexit
import base64
import ctypes
import hashlib
import json
import math
import sys

import torch


class _Handle(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_byte * 64)]


def _import(handle, size):
    torch.cuda.init()
    device = torch.device("cuda", 0)
    driver = ctypes.CDLL("libcuda.so.1")
    pointer = ctypes.c_uint64()
    view = torch.empty(0, device=device, dtype=torch.uint8)  # Establish the CUDA context.
    with torch.cuda.device(device):
        # cuIpcOpenMemHandle takes the opaque handle by value.
        rc = driver.cuIpcOpenMemHandle_v2(
            ctypes.byref(pointer), _Handle.from_buffer_copy(handle), 1
        )
        if rc:
            raise RuntimeError(f"cuIpcOpenMemHandle failed ({rc})")

    def close():
        with torch.cuda.device(device):
            torch.cuda.synchronize()
            rc = driver.cuIpcCloseMemHandle(pointer)
            if rc:
                raise RuntimeError(f"cuIpcCloseMemHandle failed ({rc})")

    # Storage is non-owning. Go waits for the importer to exit before freeing.
    atexit.register(close)
    storage = torch._C._construct_storage_from_data_pointer(pointer.value, device, size)
    return view.set_(storage, 0, (size,))


def reserve(name, specs, *, revision=None):
    """Return aligned views and whether a previous worker populated the block."""
    layout = []
    size = 0
    for key, (shape, dtype) in specs.items():
        size = (size + 255) & ~255
        length = math.prod(shape) * dtype.itemsize
        layout.append((key, tuple(shape), str(dtype), size, length))
        size += length
    fingerprint = hashlib.sha256(json.dumps([revision, layout]).encode()).hexdigest()
    request = dict(name=name, size=size, layout=fingerprint)
    # Inference redirects diagnostics to stderr. Only this private worker pipe
    # carries allocation requests and replies, never the command payload.
    print("\n__SLUGBOT_WEIGHTS__" + json.dumps(request), file=sys.__stdout__, flush=True)
    reply = json.loads(sys.stdin.readline())
    block = _import(base64.b64decode(reply["handle"], validate=True), size)
    views = {}
    for key, shape, _, offset, length in layout:
        dtype = specs[key][1]
        views[key] = block.narrow(0, offset, length).view(dtype).view(shape)
    return views, reply["reuse"]


@torch.no_grad()
def bind_module(name, module, load, dtype=None):
    """Bind a constructed CPU module, running its checkpoint loader only once."""
    # Use the original objects to preserve tied parameters and weight-norm
    # hooks. Include nonpersistent buffers that need to follow the model.
    tensors = dict(module.named_parameters())
    tensors.update(module.named_buffers())
    specs = {key: (value.shape, dtype if dtype and value.is_floating_point() else value.dtype)
             for key, value in tensors.items()}
    views, reuse = reserve(name, specs)
    if not reuse:
        load()
        for key, value in tensors.items():
            views[key].copy_(value)
    # Module._apply implements the same device transition as Module.to(),
    # including replacement of CPU Parameters with their CUDA equivalents.
    by_id = {id(value): views[key] for key, value in tensors.items()}
    module._apply(lambda value: by_id[id(value)])
    return module.eval().requires_grad_(False)


def bind_audio(model, load):
    """Stable Audio registers the diffusion model but hides frozen encoders."""
    bind_module("audio", model, load, torch.float16)
    for name, child in model.named_modules():
        encoder = vars(child).get("model")
        if isinstance(encoder, torch.nn.Module):
            bind_module(f"encoder:{name}", encoder, lambda: None)
    return model
