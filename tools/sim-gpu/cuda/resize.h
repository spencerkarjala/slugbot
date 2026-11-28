#pragma once
#include <cuda_runtime.h>

namespace sim {
enum Format { Bytes, Quantum, Normalized }; // RGBA8, Q16 float4, or unit float4.
enum Filter { Mitchell, Lanczos3 };
struct Shape {
    int w, h;
};
inline size_t area(Shape s) { return size_t(s.w) * s.h; }

// Input and output are tightly packed straight RGBA buffers on the device.
// Supply scratch of resize_scratch_bytes and synchronize before reuse from a
// different stream. Alpha enables opacity-weighted filtering of the RGB channels.
size_t resize_scratch_bytes(Shape input, Shape output);
void resize(const void *src, Format src_format, Shape input, void *dst, Format dst_format,
            Shape output, float4 *scratch, bool alpha, Filter filter);
} // namespace sim
