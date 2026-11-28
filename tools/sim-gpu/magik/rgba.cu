#include "../cuda/resize.h"
#include "rgba.h"
#include "workspace.h"
#include <algorithm>
#include <climits>
#include <condition_variable>
#include <mutex>
#include <new>

using namespace sim;

// One live batch owns the VRAM budget. Go can open and close on different
// threads, so hold the mutex only while changing ownership.
namespace {
std::mutex budget_mutex;
std::condition_variable budget_available;
bool budget_in_use = false;
} // namespace

struct MagikBatch {
    Shape original, working, carved;
    Format format;
    bool alpha;
    int capacity;
    size_t stride, io_bytes;
    char *work;
    void *io;
    float4 *tmp;
};

extern "C" MagikBatch *magik_batch_open(int w, int h, int requested, int quantum, int alpha,
                                        int *capacity) {
    if (w <= 0 || h <= 0 || requested <= 0 || (size_t)w * h > INT_MAX / 4)
        return nullptr;
    Shape original{w, h};
    double scale = std::min(1.0, 800.0 / std::max(w, h));
    Shape work{int(w * scale + 0.5), int(h * scale + 0.5)};
    if (work.w < 6 || work.h < 6)
        return nullptr; // The reference special-cases tiny axes.
    Shape carved{(work.w / 2) * 3 / 2, (work.h / 2) * 3 / 2};
    size_t stride = magik_animation_stride(work.w, work.h);
    size_t io = area(original) * (quantum ? sizeof(float4) : sizeof(uchar4));
    size_t temp =
        std::max(resize_scratch_bytes(carved, original), resize_scratch_bytes(original, work));
    MagikBatch *b = new (std::nothrow)
        MagikBatch{original, work,    carved, quantum ? Quantum : Bytes, alpha != 0, 0, stride, io,
                   nullptr,  nullptr, nullptr};
    if (!b)
        return nullptr;
    {
        std::unique_lock<std::mutex> lock(budget_mutex);
        budget_available.wait(lock, [] { return !budget_in_use; });
        budget_in_use = true;
    }
    size_t fixed = io + temp, budget = magik_cuda_budget();
    int count = budget > fixed ? std::min(size_t(requested), (budget - fixed) / stride) : 0;
    // Scratch for transfers and both resize passes is shared across the batch.
    if (count && cudaMalloc(&b->io, io) == cudaSuccess &&
        cudaMalloc(&b->tmp, temp) == cudaSuccess) {
        while (count && !(b->work = (char *)magik_cuda_allocate(count * stride)))
            count /= 2;
        if (count) {
            *capacity = b->capacity = count;
            return b;
        }
    }
    magik_batch_close(b);
    cudaGetLastError();
    return nullptr;
}
extern "C" int magik_batch_put(MagikBatch *b, int slot, const void *pixels) {
    if (slot < 0 || slot >= b->capacity ||
        cudaMemcpy(b->io, pixels, b->io_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return 0;
    resize(b->io, b->format, b->original, b->work + slot * b->stride, Normalized, b->working,
           b->tmp, b->alpha, b->alpha ? Mitchell : Lanczos3);
    // Per-thread default streams: Go may use a different OS thread on its next call.
    return cudaGetLastError() == cudaSuccess &&
           cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
}
extern "C" int magik_batch_run(MagikBatch *b, int count, double scale) {
    return count > 0 && count <= b->capacity &&
           magik_cuda_animation(b->work, b->stride, count, b->working.w, b->working.h,
                                int(scale / 2), int(scale));
}
extern "C" int magik_batch_get(MagikBatch *b, int slot, void *pixels) {
    if (slot < 0 || slot >= b->capacity)
        return 0;
    resize(b->work + slot * b->stride, Normalized, b->carved, b->io, b->format, b->original, b->tmp,
           b->alpha, Mitchell);
    return cudaGetLastError() == cudaSuccess &&
           cudaMemcpy(pixels, b->io, b->io_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}
extern "C" void magik_batch_close(MagikBatch *b) {
    if (!b)
        return;
    cudaFree(b->io);
    cudaFree(b->tmp);
    cudaFree(b->work);
    delete b;
    {
        std::lock_guard<std::mutex> lock(budget_mutex);
        budget_in_use = false;
    }
    budget_available.notify_one();
}
