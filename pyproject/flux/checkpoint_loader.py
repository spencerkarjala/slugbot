"""Read image-model weights with Linux O_DIRECT, bypassing the file page cache."""
import json
import mmap
import os
from pathlib import Path
import struct

import safetensors.torch as st
import torch


class DirectReader:
    """Aligned direct I/O with a bounded, temporary anonymous scratch buffer."""

    def __init__(self, path):
        self.path = Path(path)
        if not hasattr(os, "O_DIRECT"):
            raise RuntimeError("Uncached checkpoint loading requires Linux O_DIRECT")
        # No cached fallback: it could silently read the corrupted cached pages.
        self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
        self.size = os.fstat(self.fd).st_size
        self.buffer = mmap.mmap(-1, 8 * 1024 * 1024)  # Anonymous RAM, not a file mapping.

    def read_at(self, offset, length):
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ValueError(f"Truncated checkpoint: {self.path.name}")
        result = bytearray(length)
        copied = 0
        while copied < length:
            position = offset + copied
            aligned = position // 4096 * 4096
            skip = position - aligned
            wanted = min(length - copied, len(self.buffer) - skip)
            read_size = (skip + wanted + 4095) // 4096 * 4096
            view = memoryview(self.buffer)[:read_size]
            try:
                got = os.preadv(self.fd, [view], aligned)
                if got < skip + wanted:
                    raise OSError(f"Short direct read: {self.path.name}")
                result[copied:copied + wanted] = view[skip:skip + wanted]
            finally:
                view.release()
            copied += wanted
        return result

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.buffer.close()
        try:
            # Also release any old, clean cached pages left by earlier loaders.
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(self.fd)


def managed():
    return os.environ.get("SLUGBOT_WEIGHT_STORE") == "1"


def _reserve_checkpoint(reader, entries, convert):
    from shared_weights import reserve

    types = {"BF16": torch.bfloat16, "I64": torch.int64, "U8": torch.uint8,
             "F16": torch.float16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}
    specs = {}
    for key, info in entries:
        dtype = types[info["dtype"]]
        if convert:
            dtype = convert(key, dtype)
        specs[key] = (info["shape"], dtype)
    stat = os.fstat(reader.fd)
    return reserve(str(reader.path.resolve()), specs, revision=(stat.st_size, stat.st_mtime_ns))


def iter_checkpoint(path, *, convert=None):
    """Stream into Go-owned storage or yield CPU tensors for standalone use."""
    with DirectReader(path) as reader:
        header_size = struct.unpack("<Q", reader.read_at(0, 8))[0]
        if header_size > 100_000_000:
            raise ValueError(f"Checkpoint header too large: {Path(path).name}")
        header = json.loads(reader.read_at(8, header_size))
        data_start = 8 + header_size
        entries = [(key, value) for key, value in header.items() if key != "__metadata__"]
        entries.sort(key=lambda pair: pair[1]["data_offsets"][0])
        views = None
        if managed():
            views, reuse = _reserve_checkpoint(reader, entries, convert)
            if reuse:
                yield from views.items()
                return
        previous_end = 0
        for key, info in entries:
            start, end = info["data_offsets"]
            if start != previous_end or end < start or data_start + end > reader.size:
                raise ValueError(f"Invalid checkpoint offsets: {Path(path).name}: {key}")
            previous_end = end
            # Let safetensors validate dtype, shape, and byte count. Construct a
            # single-tensor payload so no full-file RAM copy/cache is retained.
            single = {"tensor": {**info, "data_offsets": [0, end - start]}}
            encoded = json.dumps(single, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            payload = struct.pack("<Q", len(encoded)) + encoded + reader.read_at(data_start + start, end - start)
            tensor = st.load(payload)["tensor"]
            del payload
            if views is not None:
                views[key].copy_(tensor)
                tensor = views[key]
            yield key, tensor
            del tensor
        if data_start + previous_end != reader.size:
            raise ValueError(f"Unexpected trailing checkpoint data: {Path(path).name}")


def load_checkpoint(path, *, convert=None):
    return dict(iter_checkpoint(path, convert=convert))
