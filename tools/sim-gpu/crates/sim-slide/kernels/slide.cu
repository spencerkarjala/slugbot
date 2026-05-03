extern "C" __global__ void slide_kernel(
    unsigned char* dst,
    const unsigned char* src,
    int srcW, int srcH,
    int dstW, int dstH,
    float offsetX, float offsetY,
    int srcFrames)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int frame = blockIdx.z;
    if (x >= dstW || y >= dstH) return;

    int src_frame = frame % srcFrames;
    int dst_idx = (frame * dstH * dstW + y * dstW + x) * 4;

    int x_offset = ((x - __float2int_rn(offsetX * (float)frame)) % srcW + srcW) % srcW;
    int y_offset = ((y - __float2int_rn(offsetY * (float)frame)) % srcH + srcH) % srcH;
    int src_idx = (src_frame * srcH * srcW + y_offset * srcW + x_offset) * 4;

    dst[dst_idx + 0] = src[src_idx + 0];
    dst[dst_idx + 1] = src[src_idx + 1];
    dst[dst_idx + 2] = src[src_idx + 2];
    dst[dst_idx + 3] = src[src_idx + 3];
}
