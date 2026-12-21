# Native CUDA magik

The bot calls `libsim_magik.so` in process. It bounds the working image to 800 pixels per side, carves seams in batches, and resizes each result to the input dimensions on the GPU. One CUDA block carves each frame. The standalone RGBA library has no ImageMagick dependency.

## Temporal modes

Plain `.sim magik` carves each frame independently. For animated images and videos, choose one of the following flags. Each works with `-scale` in either order, for example `.sim magik -tr -scale 4`. Stills keep the usual effect.

| Command | How the distortion moves |
| --- | --- |
| `.sim magik -tr` | Temporal regularization favors the previous frame's seam but lets it move when the image changes. |
| `.sim magik -ssm` | A shared seam map computed from the clip's mean brightness keeps the warp fixed across all frames. |
| `.sim magik -3d` | Connected seam surfaces can move by one grid column per frame. A forward pass and a backward refinement approximate the joint optimization in windows of 32 frames. The last surface positions constrain the next window. |

These modes run on the CPU in `internal/magik` and require no CUDA rebuild. They plan the same shrink and grow stages on a grid with a longest side of at most 224 cells. The renderer interpolates the resulting coordinates and samples full-resolution color from each frame separately. It uses one extra RGBA frame of scratch space. The timing, loop count, and video audio go through the usual media encoder.

## Build

From the repository root, build for the installed GPU and CUDA host compiler:

```sh
tools/sim-gpu/magik/build-native.sh
```

For an RTX 3090 with the GCC 14 host compiler use `CUDAARCH=sm_86 CUDAHOSTCXX=g++-14`. The default output directory is `tools/sim-gpu/target/magik-cuda`. Pass another directory to the script and set `SLUGBOT_MAGIK_CUDA_DIR` to load from there. Restart the bot after rebuilding a loaded library.

With ImageMagick 7 development headers available, the script also builds a MagickWand companion for still-image codecs, automatic orientation, metadata, and the CPU fallback. Small stills use CPU when both original dimensions are below 1000 and scale is below 6. Large or high-scale RGB stills use CUDA. Unusual sample layouts and tiny working dimensions use the reference CPU effect. Installations without the native libraries can use the ImageMagick CLI fallback.

## Using frames from another helper

CUDA helpers can reuse the separable Mitchell and Lanczos resampler in `tools/sim-gpu/cuda/resize.h`. It accepts device buffers and caller-owned scratch so intermediate images stay on the GPU.

`VideoFile.EditRGBA` calls a transform with an ordered `RGBAFrames` store and handles decoding, encoding, frame timing, loop counts, and cleanup. Use `Transform` for a per-frame operation. For batch operations, use `Frame(i)` to borrow straight RGBA pixels and `Save(i, pixels)` to commit edits before borrowing another frame. Animated WebP goes directly to libwebp. For MP4, libavformat streams the transformed raw frames with their timestamps into FFmpeg's H.264 encoder, keeping the original audio mapping.

Resident decoded pixels share a 4 GiB budget across these edits. RAM is committed as frames arrive and released after encoding. When another frame would exceed the budget, overflow uses an unlinked temporary file in the user's disk cache and reuses the last RAM slot for paging. FFmpeg, the codecs, and compressed input/output have separate memory needs.

CUDA independently budgets the smaller of 4 GiB and free VRAM, reserving 512 MiB for the runtime. The transfer and resampling buffers count toward that limit. Carving uses the remaining space for as many frames as fit and retries smaller allocations if needed.

## Reference filter

The original ImageMagick filter and patched liblqr are available for comparison. To build them alongside the direct library:

```sh
git clone --branch v0.4.3 --depth 1 https://github.com/carlobaldassi/liblqr.git /tmp/liblqr-0.4.3
tools/sim-gpu/magik/build.sh /tmp/liblqr-0.4.3
python tools/sim-gpu/magik/verify.py --bench
```

`verify.py` compares that reference filter against stock ImageMagick. The Go integration tests exercise the bot's direct media path.
