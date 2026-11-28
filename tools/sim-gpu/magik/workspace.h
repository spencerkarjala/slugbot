#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// One brightness cache, four index maps, two float maps and one row of seams.
static inline size_t magik_map_bytes(size_t width, size_t height) {
    return width * height * (sizeof(double) + 4 * sizeof(int) + 2 * sizeof(float))
           + height * sizeof(int);
}

size_t magik_cuda_budget(void);
// Two RGBA float buffers and an extra packed index map let a block carve
// all four axes of its frame without a host round trip between seams.
static inline size_t magik_animation_stride(size_t w, size_t h) {
    size_t n = w * h;
    size_t bytes = magik_map_bytes(w < h ? w : h, w < h ? h : w)
                   + n * (8 * sizeof(float) + sizeof(int));
    return (bytes + 15) & ~(size_t)15;
}
int magik_cuda_upload(void *device, const float *rgba, size_t pixels);
int magik_cuda_download(float *rgba, const void *device, size_t pixels);
int magik_cuda_animation(void *buffer, size_t stride, int frames, int width, int height,
                         int shrink_step, int grow_step);
void *magik_cuda_allocate(size_t bytes);
void magik_cuda_release(void *buffer);
void magik_cuda_bind(void *buffer, size_t bytes);

#ifdef __cplusplus
}
#endif
