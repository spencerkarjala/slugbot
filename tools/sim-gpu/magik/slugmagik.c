// ImageMagick list filter for coalesced animation frames. The existing CLI
// still handles orientation, bounding, final resize, metadata and encoding.
#include <MagickCore/MagickCore.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "workspace.h"

typedef struct {
    Image *source, *result;
    ExceptionInfo *error;
    size_t offset, bytes;
} Frame;

static size_t frame_bytes(const Image *image)
{
    // Axes can be transposed. Every pass fits inside the original working frame.
    size_t w = image->columns < 800 ? image->columns : 800;
    size_t h = image->rows < 800 ? image->rows : 800;
    size_t bytes = w > h ? magik_map_bytes(h, w) : magik_map_bytes(w, h);
    return (bytes + 7) & ~(size_t)7; // Each slice starts on a double boundary.
}

static int supports_animation_kernel(const Image *image)
{
    size_t channels = GetPixelChannels(image);
    return image->storage_class == DirectClass && image->columns >= 6 && image->rows >= 6 &&
           image->columns <= 800 && image->rows <= 800 && (channels == 3 || channels == 4) &&
           GetPixelChannelChannel(image, 0) == RedPixelChannel &&
           GetPixelChannelChannel(image, 1) == GreenPixelChannel &&
           GetPixelChannelChannel(image, 2) == BluePixelChannel &&
           (channels == 3 || GetPixelChannelChannel(image, 3) == AlphaPixelChannel);
}

// Match the normalized float packets ImageMagick supplies to liblqr.
static int upload_frame(const Image *in, void *device, float *rgba, ExceptionInfo *error)
{
    size_t channels = GetPixelChannels(in);
    for (size_t y = 0; y < in->rows; ++y) {
        const Quantum *p = GetVirtualPixels(in, 0, y, in->columns, 1, error);
        if (!p) return 0;
        float *q = rgba + 4 * y * in->columns;
        for (size_t x = 0; x < in->columns; ++x, p += channels, q += 4) {
            q[3] = 1;
            for (size_t c = 0; c < channels; ++c) q[c] = (float)(QuantumScale * (double)p[c]);
        }
    }
    return magik_cuda_upload(device, rgba, in->columns * in->rows);
}

static int download_frame(Frame *frame, const void *device, float *rgba, ExceptionInfo *error)
{
    const Image *in = frame->source;
    size_t width = (in->columns / 2) * 3 / 2, height = (in->rows / 2) * 3 / 2;
    if (!magik_cuda_download(rgba, device, width * height)) return 0;
    Image *out = frame->result = CloneImage(in, width, height, MagickTrue, error);
    if (!out) return 0;
    size_t channels = GetPixelChannels(out);
    for (size_t y = 0; y < height; ++y) {
        Quantum *q = QueueAuthenticPixels(out, 0, y, width, 1, error);
        if (!q) return 0;
        const float *p = rgba + 4 * y * width;
        for (size_t x = 0; x < width; ++x, q += channels, p += 4)
            for (size_t c = 0; c < channels; ++c) q[c] = ClampToQuantum(QuantumRange * p[c]);
        if (!SyncAuthenticPixels(out, error)) return 0;
    }
    return 1;
}

static int carve_animation(Frame *frames, int count, char *device, double scale, ExceptionInfo *error)
{
    const Image *first = frames[0].source;
    float *rgba = AcquireQuantumMemory(first->columns * first->rows, 4 * sizeof(*rgba));
    if (!rgba) return 0;
    int ok = 1;
    for (int i = 0; ok && i < count; ++i)
        ok = upload_frame(frames[i].source, device + frames[i].offset, rgba, error);
    if (ok)
        ok = magik_cuda_animation(device, frames[0].bytes, count, (int)first->columns,
                                  (int)first->rows, (int)(scale / 2), (int)scale);
    for (int i = 0; ok && i < count; ++i)
        ok = download_frame(&frames[i], device + frames[i].offset, rgba, error);
    RelinquishMagickMemory(rgba);
    if (ok && getenv("SLUGBOT_MAGIK_CUDA_TRACE"))
        fprintf(stderr, "sim-magik CUDA: %d frames in one carving kernel\n", count);
    return ok;
}

static void carve_single(Frame *frame, char *buffer, double scale)
{
    Image *in = frame->source;
    frame->error = AcquireExceptionInfo();
    magik_cuda_bind(buffer + frame->offset, frame->bytes);
    size_t w = in->columns / 2, h = in->rows / 2;
    Image *small = LiquidRescaleImage(in, w ? w : 1, h ? h : 1,
                                      (int)(scale / 2), 0, frame->error);
    if (small) {
        frame->result = LiquidRescaleImage(small, small->columns * 3 / 2,
                                           small->rows * 3 / 2, (int)scale, 0, frame->error);
        DestroyImage(small);
    }
    magik_cuda_bind(NULL, 0);
}

ModuleExport size_t slugmagikImage(Image **images, int argc, const char **argv,
                                  ExceptionInfo *exception)
{
    char *end = NULL;
    double scale = argc == 1 ? strtod(argv[0], &end) : 0;
    if (!end || *end || !isfinite(scale) || scale < 1 || scale > 10) {
        ThrowMagickException(exception, GetMagickModule(), OptionError,
                             "InvalidArgument", "%s", "slugmagik requires a scale in [1, 10]");
        return 0;
    }
    size_t limit = GetImageListLength(*images);
    size_t threads = GetMagickResourceLimit(ThreadResource);
    int animation = limit > 1;
    if (limit > INT_MAX) limit = INT_MAX;
    if (!limit) limit = 1;
    Frame *batch = AcquireQuantumMemory(limit, sizeof(*batch));
    if (!batch) {
        ThrowMagickException(exception, GetMagickModule(), ResourceLimitError,
                             "MemoryAllocationFailed", "%s", "magik frame batch");
        return 0;
    }
    Image *next = *images;
    while (next) {
        size_t budget = magik_cuda_budget(), used = 0;
        int fused = animation && supports_animation_kernel(next);
        size_t max_frames = (!fused && threads < limit) ? threads : limit;
        int count = 0;
        for (Image *in = next; in && (size_t)count < max_frames; in = GetNextImageInList(in)) {
            if (fused && (in->columns != next->columns || in->rows != next->rows ||
                          !supports_animation_kernel(in))) break;
            size_t bytes = fused ? magik_animation_stride(in->columns, in->rows) : frame_bytes(in);
            if (bytes > budget - used) break;
            batch[count++] = (Frame){.source = in, .offset = used, .bytes = bytes};
            used += bytes;
        }
        char *buffer = NULL;
        // Another GPU job can take memory between the free-memory query and allocation.
        while (count > 0) {
            const Frame *last = &batch[count - 1];
            used = last->offset + last->bytes;
            buffer = magik_cuda_allocate(used);
            if (buffer) break;
            count /= 2;
        }
        if (!buffer) {
            ThrowMagickException(exception, GetMagickModule(), ResourceLimitError,
                                 "MemoryAllocationFailed", "%s", "magik CUDA workspace");
            break;
        }
        next = GetNextImageInList(batch[count - 1].source);
        if (getenv("SLUGBOT_MAGIK_CUDA_TRACE"))
            fprintf(stderr, "sim-magik batch: %d frames, %zu workspace bytes\n", count, used);
        if (fused) {
            if (!carve_animation(batch, count, buffer, scale, exception))
                ThrowMagickException(exception, GetMagickModule(), ResourceLimitError,
                                     "UnableToProcessImage", "%s", "magik CUDA animation");
        } else {
            #pragma omp parallel for num_threads(count) if(count > 1)
            for (int i = 0; i < count; ++i) carve_single(&batch[i], buffer, scale);
        }
        magik_cuda_release(buffer);
        for (int i = 0; i < count; ++i) {
            Frame *frame = &batch[i];
            if (frame->error) {
                InheritException(exception, frame->error);
                DestroyExceptionInfo(frame->error);
            }
            if (frame->result) {
                if (frame->source == *images) *images = frame->result;
                ReplaceImageInList(&frame->source, frame->result);
            }
        }
        if (exception->severity >= ErrorException) break;
    }
    RelinquishMagickMemory(batch);
    // The CLI can report success for a partial result if it gets the success signature.
    return exception->severity >= ErrorException ? 0 : MagickImageFilterSignature;
}
