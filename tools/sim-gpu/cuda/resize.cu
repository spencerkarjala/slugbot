// Separable resampling in Q16-HDRI sample units.
#include "resize.h"
#include <cmath>

namespace sim {
namespace {
bool horizontal_first(Shape a, Shape b) {
    return double(b.w) * (1.0 / a.w) > double(b.h) * (1.0 / a.h);
}
Shape intermediate(Shape a, Shape b) {
    return horizontal_first(a, b) ? Shape{b.w, a.h} : Shape{a.w, b.h};
}
__device__ float4 load(const void *in, int i, Format f) {
    if (f == Bytes) {
        uchar4 p = static_cast<const uchar4 *>(in)[i];
        return make_float4(p.x * 257, p.y * 257, p.z * 257, p.w * 257);
    }
    float4 p = static_cast<const float4 *>(in)[i];
    if (f == Normalized) {
        p.x *= 65535.f;
        p.y *= 65535.f;
        p.z *= 65535.f;
        p.w *= 65535.f;
    }
    return p;
}
__device__ unsigned char byte_sample(float v) {
    return (unsigned char)fminf(255.f, fmaxf(0.f, v / 257.f + 0.5f));
}
__device__ void store(void *out, int i, Format f, float4 p) {
    if (f == Bytes) {
        static_cast<uchar4 *>(out)[i] =
            make_uchar4(byte_sample(p.x), byte_sample(p.y), byte_sample(p.z), byte_sample(p.w));
    } else {
        if (f == Normalized) {
            constexpr double factor = 1.0 / 65535;
            p = make_float4(p.x * factor, p.y * factor, p.z * factor, p.w * factor);
        }
        static_cast<float4 *>(out)[i] = p;
    }
}
// Minimax sinc coefficients from ImageMagick's Q16 SincFast (N. Robidoux
// and C. Racette). Using the same approximation matters at seam-cost ties.
__device__ double sinc16(double x) {
    constexpr double coefficients[] = {0.173611107357320220183368594093166520811e-2,
                                       -0.384240921114946632192116762889211361285e-3,
                                       0.394201182359318128221229891724947048771e-4,
                                       -0.250963301609117217660068889165550534856e-5,
                                       0.111902032818095784414237782071368805120e-6,
                                       -0.372895101408779549368465614321137048875e-8,
                                       0.957694196677572570319816780188718518330e-10,
                                       -0.187208577776590710853865174371617338991e-11,
                                       0.253524321426864752676094495396308636823e-13,
                                       -0.177084805010701112639035485248501049364e-15};
    double xx = x * x, p = coefficients[9];
    for (int i = 8; i >= 0; --i)
        p = coefficients[i] + xx * p;
    return (xx - 1) * (xx - 4) * (xx - 9) * (xx - 16) * p;
}
__device__ double weight(double x, bool lanczos) {
    x = fabs(x);
    if (lanczos) {
        if (x >= 3)
            return 0;
        return sinc16(x) * sinc16(x * (1.0 / 3));
    }
    constexpr double b = 1.0 / 3, c = b;
    if (x < 1)
        return 1.0 - b / 3 + x * x * ((-3 + 2 * b + c) + x * (2 - 1.5 * b - c));
    if (x < 2)
        return (4.0 / 3 * b + 4 * c) +
               x * ((-8 * c - 2 * b) + x * ((b + 5 * c) + x * (-b / 6 - c)));
    return 0;
}
__global__ void convert(const void *src, Format sf, void *dst, Format df, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        store(dst, i, df, load(src, i, sf));
}
__global__ void axis(const void *src, Format sf, Shape a, void *dst, Format df, Shape b,
                     bool horizontal, bool alpha, bool lanczos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.w * b.h)
        return;
    int x = i % b.w, y = i / b.w, n = horizontal ? a.w : a.h;
    double factor = (horizontal ? b.w : b.h) * (1.0 / n);
    double radius = fmax(1.0, 1.0 / factor + 1e-12);
    double center = ((horizontal ? x : y) + 0.5) / factor + 1e-12;
    double support = (lanczos ? 3 : 2) * radius;
    int start = int(fmax(center - support + 0.5, 0.0)),
        end = int(fmin(center + support + 0.5, double(n)));
    double inv = 1.0 / radius, total = 0;
    for (int j = start; j < end; ++j)
        total += weight(inv * (j - center + 0.5), lanczos);
    double norm = total ? 1.0 / total : 1.0;
    double r = 0, g = 0, blue = 0, opacity = 0, gamma = 0;
    for (int j = start; j < end; ++j) {
        float4 p = load(src, horizontal ? y * a.w + j : j * a.w + x, sf);
        double w = weight(inv * (j - center + 0.5), lanczos) * norm;
        opacity += w * p.w;
        if (alpha) {
            w = w * (1.0 / 65535) * p.w;
            gamma += w;
        }
        r += w * p.x;
        g += w * p.y;
        blue += w * p.z;
    }
    double gain = alpha ? 1.0 / copysign(fmax(fabs(gamma), 1e-12), gamma) : 1.0;
    store(dst, i, df, make_float4(r * gain, g * gain, blue * gain, opacity));
}
} // namespace

size_t resize_scratch_bytes(Shape input, Shape output) {
    return input.w == output.w && input.h == output.h
               ? 0
               : area(intermediate(input, output)) * sizeof(float4);
}
void resize(const void *src, Format sf, Shape a, void *dst, Format df, Shape b, float4 *tmp,
            bool alpha, Filter filter) {
    if (a.w == b.w && a.h == b.h) {
        convert<<<(area(b) + 255) / 256, 256>>>(src, sf, dst, df, int(area(b)));
        return;
    }
    Shape m = intermediate(a, b);
    bool horizontal = horizontal_first(a, b);
    axis<<<(area(m) + 255) / 256, 256>>>(src, sf, a, tmp, Quantum, m, horizontal, alpha,
                                         filter == Lanczos3);
    axis<<<(area(b) + 255) / 256, 256>>>(tmp, Quantum, m, dst, df, b, !horizontal, alpha,
                                         filter == Lanczos3);
}
} // namespace sim
