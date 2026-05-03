extern "C" __global__ void spin_kernel(
    unsigned char* dst,
    const unsigned char* src,
    int srcW, int srcH,
    int dstW, int dstH,
    float anglePerFrame,
    int srcFrames)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int frame = blockIdx.z;
    if (x >= dstW || y >= dstH) return;

    int src_frame = frame % srcFrames;
    int dst_idx = (frame * dstH * dstW + y * dstW + x) * 4;

    float theta = anglePerFrame * (float)frame;
    float ct = cosf(theta);
    float st = sinf(theta);

    float dcx = (float)dstW * 0.5f;
    float dcy = (float)dstH * 0.5f;
    float scx = (float)srcW * 0.5f;
    float scy = (float)srcH * 0.5f;

    float dx = (float)x - dcx;
    float dy = (float)y - dcy;
    float sx = dx * ct + dy * st + scx;
    float sy = -dx * st + dy * ct + scy;

    int sxi = __float2int_rn(sx);
    int syi = __float2int_rn(sy);

    if (sxi < 0 || sxi >= srcW || syi < 0 || syi >= srcH) {
        dst[dst_idx + 0] = 0;
        dst[dst_idx + 1] = 0;
        dst[dst_idx + 2] = 0;
        dst[dst_idx + 3] = 0;
        return;
    }

    int src_idx = (src_frame * srcH * srcW + syi * srcW + sxi) * 4;
    dst[dst_idx + 0] = src[src_idx + 0];
    dst[dst_idx + 1] = src[src_idx + 1];
    dst[dst_idx + 2] = src[src_idx + 2];
    dst[dst_idx + 3] = src[src_idx + 3];
}
