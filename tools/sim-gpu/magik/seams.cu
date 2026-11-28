// CUDA seam selection for liblqr 0.4.3's default brightness-gradient carver.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "workspace.h"

namespace {
constexpr int max_side = 800;

struct Maps {
    int *raw;          // Current row/column -> original pixel index.
    int *column;       // Original pixel index -> current column.
    int *parent;       // Best predecessor, in original pixel indices.
    float *cost;       // Persistent cumulative path cost for each original pixel.
    float *energy;     // Current horizontal gradient in packed row order.
    int *seam;         // Column removed from each row on the previous iteration.
    int *level;        // Output: order in which original pixels were removed.
};

// Each block packs a row after deletion. Stage its old coordinates first so
// reading the right-hand neighbor cannot race a different warp's writes.
__global__ void prepare_rows(Maps m, const double *brightness, int pitch, int width, bool first) {
    __shared__ int index[max_side];
    const int x = threadIdx.x;
    const int y = blockIdx.x;
    const int row = y * pitch;
    if (x < width) {
        index[x] = first ? row + x : m.raw[row + x + (x >= m.seam[y])];
    }
    __syncthreads();
    if (x >= width) return;

    int id = index[x];
    m.raw[row + x] = id;
    m.column[id] = x;
    double gradient = brightness[index[min(x + 1, width - 1)]] - brightness[index[max(x - 1, 0)]];
    if (x > 0 && x + 1 < width) gradient *= 0.5;
    m.energy[row + x] = static_cast<float>(fabs(gradient));
}

// The minimum-cost candidates in a row are independent once the preceding
// row is visible. Keep two rows in shared memory; one block covers the width.
__device__ void score_frame(Maps m, int pitch, int width, int height, int step, bool first) {
    __shared__ float costs[2][max_side];
    __shared__ int ids[2][max_side];
    __shared__ unsigned changes[(max_side + 31) / 32];
    __shared__ int next_lo, next_hi;
    const int x = threadIdx.x;
    for (int y = 0; y < height; ++y) {
        int lo = 0, hi = width - 1;
        if (!first) {
            // A removed seam changes radius-one energy in its row and neighbors.
            int a = m.seam[max(y - 1, 0)], b = m.seam[y], c = m.seam[min(y + 1, height - 1)];
            lo = max(0, min(a, min(b, c)) - 1);
            hi = min(width - 1, max(a, max(b, c)));
            if (y) {
                lo = max(0, min(lo, next_lo) - step);
                hi = min(width - 1, max(hi, next_hi) + step);
            }
        }
        const int current = y & 1, prev = current ^ 1;
        bool changed = false;
        if (x < width) {
            const int offset = y * pitch + x;
            const int id = m.raw[offset];
            if (x >= lo && x <= hi) {
                float cost = m.energy[offset];
                if (y) {
                    int best = max(0, x - step);
                    for (int j = best + 1; j <= min(x + step, width - 1); ++j) {
                        // liblqr's default scan favors the leftmost equal cost.
                        if (costs[prev][j] < costs[prev][best]) best = j;
                    }
                    cost += costs[prev][best];
                    int parent = ids[prev][best];
                    changed = first || parent != m.parent[id] || fabsf(cost - m.cost[id]) >= 1e-5;
                    if (changed) {
                        m.cost[id] = cost;
                        m.parent[id] = parent;
                    }
                } else {
                    m.cost[id] = cost;
                }
            }
            costs[current][x] = m.cost[id];
            ids[current][x] = id;
        }

        if (!first) {
            unsigned mask = __ballot_sync(0xffffffff, changed);
            if ((x & 31) == 0) changes[x / 32] = mask;
            __syncthreads();
            if (x == 0) {
                next_lo = lo;
                next_hi = hi;
                if (y) {
                    int left = hi + 1, right = lo - 1;
                    for (unsigned w = 0; w < blockDim.x / 32; ++w) {
                        if (!changes[w]) continue;
                        left = min(left, int(w * 32) + __ffs(changes[w]) - 1);
                        right = max(right, int(w * 32) + 31 - __clz(changes[w]));
                    }
                    // Match the reference's leading trim and one trailing sentinel.
                    next_lo = left;
                    next_hi = min(hi, right + 1);
                }
            }
        }
        __syncthreads();
    }
}

__device__ void trace_frame(Maps m, int pitch, int width, int height, int level) {
    // The reference chooses the leftmost minimum in the last row.
    int id = m.raw[(height - 1) * pitch];
    for (int x = 1; x < width; ++x) {
        int candidate = m.raw[(height - 1) * pitch + x];
        if (m.cost[candidate] < m.cost[id]) id = candidate;
    }
    for (int y = height - 1; y >= 0; --y) {
        m.seam[y] = m.column[id];
        m.level[id] = level;
        if (y) id = m.parent[id];
    }
}

__global__ void score_paths(Maps m, int pitch, int width, int height, int step, bool first) {
    score_frame(m, pitch, width, height, step, first);
}

__global__ void trace_seam(Maps m, int pitch, int width, int height, int level) {
    trace_frame(m, pitch, width, height, level);
}

__host__ __device__ Maps frame_maps(double *cache, size_t n) {
    auto *values = reinterpret_cast<float *>(cache + n);
    auto *indices = reinterpret_cast<int *>(values + 2 * n);
    return {indices, indices + n, indices + 2 * n, values, values + n,
            indices + 4 * n, indices + 3 * n};
}

__device__ int packed_index(const int *previous, int row, int x, int cut, bool first) {
    return first ? row + x : previous[row + x + (x >= cut)];
}

// Slots have disjoint scratch. Each block owns one frame for the entire operation.
__global__ void carve_animation(char *buffer, size_t stride, int width, int height,
                                int shrink_step, int grow_step) {
    const int thread = threadIdx.x;
    const int area = width * height;
    auto *src = reinterpret_cast<float4 *>(buffer + blockIdx.x * stride);
    float4 *dst = src + area;
    double *brightness = reinterpret_cast<double *>(dst + area);
    Maps m = frame_maps(brightness, area);
    int *other = m.seam + max(width, height);

    for (int axis = 0; axis < 4; ++axis) {
        const bool grow = axis >= 2;
        const int target = grow ? width * 3 / 2 : width / 2;
        const int seams = abs(target - width);
        for (int i = thread; i < width * height; i += blockDim.x) {
            float4 p = src[i];
            brightness[i] = ((double(p.x) + double(p.y) + double(p.z)) / 3.0) * double(p.w);
            m.level[i] = 0;
        }
        __syncthreads();
        for (int level = 1; level <= seams; ++level) {
            const bool first = level == 1;
            const int remaining = width - level + 1;
            int *previous = m.raw;
            m.raw = other;
            other = previous;
            for (int i = thread; i < width * height; i += blockDim.x) {
                const int x = i % width;
                if (x >= remaining) continue;
                const int row = i - x;
                const int cut = first ? 0 : m.seam[i / width];
                int id = packed_index(previous, row, x, cut, first);
                int left = packed_index(previous, row, max(x - 1, 0), cut, first);
                int right = packed_index(previous, row, min(x + 1, remaining - 1), cut, first);
                m.raw[i] = id;
                m.column[id] = x;
                double gradient = brightness[right] - brightness[left];
                if (x > 0 && x + 1 < remaining) gradient *= 0.5;
                m.energy[i] = static_cast<float>(fabs(gradient));
            }
            __syncthreads();
            score_frame(m, width, remaining, height, grow ? grow_step : shrink_step, first);
            if (thread == 0) trace_frame(m, width, remaining, height, level);
            __syncthreads();
        }
        // liblqr inserts the channel-wise mean of the original left neighbor
        // and seam pixel. Transposing the output prepares the next axis.
        for (int y = thread; y < height; y += blockDim.x) {
            int out = y;
            for (int x = 0; x < width; ++x) {
                int i = y * width + x;
                float4 p = src[i];
                if (m.level[i]) {
                    if (!grow) continue;
                    float4 left = src[x ? i - 1 : i];
                    dst[out] = make_float4((left.x + p.x) * 0.5f, (left.y + p.y) * 0.5f,
                                           (left.z + p.z) * 0.5f, (left.w + p.w) * 0.5f);
                    out += height;
                }
                dst[out] = p;
                out += height;
            }
        }
        __syncthreads();
        float4 *tmp = src;
        src = dst;
        dst = tmp;
        width = height;
        height = target;
    }
}

thread_local void *workspace = nullptr;
thread_local size_t workspace_bytes = 0;

bool ok(cudaError_t err) {
    if (err == cudaSuccess) return true;
    std::fprintf(stderr, "sim-magik CUDA: %s\n", cudaGetErrorString(err));
    return false;
}
} // namespace

extern "C" size_t magik_cuda_budget(void) {
    constexpr size_t cap = size_t{4096} << 20;
    constexpr size_t runtime_headroom = size_t{512} << 20;
    size_t available, total;
    if (!ok(cudaMemGetInfo(&available, &total))) return 0;
    available = std::min(available, cap);
    return available > runtime_headroom ? available - runtime_headroom : 0;
}

extern "C" void *magik_cuda_allocate(size_t bytes) {
    void *ptr = nullptr;
    if (!ok(cudaMalloc(&ptr, bytes))) {
        cudaGetLastError(); // Allow a smaller chunk to retry after an allocation failure.
        return nullptr;
    }
    return ptr;
}

extern "C" void magik_cuda_release(void *ptr) { cudaFree(ptr); }

extern "C" int magik_cuda_upload(void *device, const float *rgba, size_t pixels) {
    return ok(cudaMemcpy(device, rgba, pixels * sizeof(float4), cudaMemcpyHostToDevice));
}

extern "C" int magik_cuda_download(float *rgba, const void *device, size_t pixels) {
    return ok(cudaMemcpy(rgba, device, pixels * sizeof(float4), cudaMemcpyDeviceToHost));
}

extern "C" int magik_cuda_animation(void *buffer, size_t stride, int frames, int width, int height,
                                    int shrink_step, int grow_step) {
    int threads = ((std::max(width, height) + 31) / 32) * 32;
    carve_animation<<<frames, threads>>>(static_cast<char *>(buffer), stride, width, height,
                                         shrink_step, grow_step);
    return ok(cudaGetLastError()) && ok(cudaStreamSynchronize(cudaStreamPerThread));
}

extern "C" void magik_cuda_bind(void *ptr, size_t bytes) {
    workspace = ptr;
    workspace_bytes = bytes;
}

// All work stays in scratch storage until the completed map is copied out.
extern "C" int magik_cuda_levels(const double *brightness, int width, int height,
                                 int count, int step, int *levels) {
    const size_t n = size_t(width) * height;
    if (!workspace || magik_map_bytes(width, height) > workspace_bytes) return 0;
    auto *cache = static_cast<double *>(workspace);
    Maps m = frame_maps(cache, n);
    if (!ok(cudaMemcpyAsync(cache, brightness, n * sizeof(double), cudaMemcpyHostToDevice, cudaStreamPerThread)) ||
        !ok(cudaMemsetAsync(m.level, 0, n * sizeof(int), cudaStreamPerThread))) return 0;

    for (int level = 1; level <= count; ++level) {
        int remaining = width - level + 1;
        int threads = ((remaining + 31) / 32) * 32;
        prepare_rows<<<height, threads>>>(m, cache, width, remaining, level == 1);
        score_paths<<<1, threads>>>(m, width, remaining, height, step, level == 1);
        trace_seam<<<1, 1>>>(m, width, remaining, height, level);
    }
    return ok(cudaGetLastError()) &&
           ok(cudaMemcpyAsync(levels, m.level, n * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread)) &&
           ok(cudaStreamSynchronize(cudaStreamPerThread));
}
