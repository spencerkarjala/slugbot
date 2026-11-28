# CUDA experiment for `.sim magik`

The optional Linux backend accelerates the liblqr seam-carving effect on CUDA. ImageMagick handles orientation, the 800-pixel working resize and the final resize.

For same-size RGB and RGBA animation frames with working dimensions of at least 6×6, one kernel launch carves a batch. Each block owns one frame, including all the horizontal and vertical shrink and grow passes. The pixels stay on the device between passes. ImageMagick's thread count does not limit the number of frames in this kernel.

The bot runs one CUDA magik request at a time. The filter takes the smaller of 4 GiB and currently free device memory, reserves 512 MiB for runtime overhead and packs as many frames as fit in the balance. The animation kernel uses about 68 bytes per working pixel for its RGBA float buffers and seam maps. If allocation fails, the filter retries with fewer frames.

Stills, tiny images and other channel layouts use liblqr 0.4.3 (commit `704a3194a9a0df7aaddbfa40306583b23407a88b`) with CUDA seam maps where applicable. Both kernels preserve the reference's tie order and incremental cost tolerance.

## Build and run

Use ImageMagick 7 with liblqr and loadable filters, the MagickCore and GLib development files, GNU libtool, and a CUDA toolkit and driver. Run the following from the repository root.

```sh
git clone --branch v0.4.3 --depth 1 https://github.com/carlobaldassi/liblqr.git /tmp/liblqr-0.4.3
tools/sim-gpu/magik/build.sh /tmp/liblqr-0.4.3
python tools/sim-gpu/magik/verify.py --bench
```

The build writes a private delegate and ImageMagick filter in `tools/sim-gpu/target/magik-cuda/`. The default build targets the visible GPU. For the RTX 3090 build tested here, `CUDAARCH=sm_86 CUDAHOSTCXX=g++-14` selects the target and host compiler explicitly.

When the bot runs from the repository root, it finds the built filter automatically. Set `SLUGBOT_MAGIK_CUDA_DIR` to use another installation directory. Only the CUDA subprocess receives the private library and filter paths.

A single still uses CPU when both original dimensions are under 1000 pixels and `-scale` is below 6. GIFs, other multi-frame images, and stills at or above either cutoff use CUDA when available. If the filter is missing or fails, the bot uses stock ImageMagick.

## Verification

`verify.py` compares decoded 16-bit RGBA samples, dimensions and GIF frame metadata against a separate stock ImageMagick process. It checks the CUDA trace for the expected batch launches, including when a reduced VRAM budget forces multiple batches. Run it with the normal system library search path. The benchmark reports median end-to-end transform time over three separate processes per backend, including CUDA startup, resize, decode and encode.
