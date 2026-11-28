// Preserve source depth, profiles and orientation when reading/writing stills.
// The RGBA animation interface needs no MagickWand calls.
#include "rgba.h"
#include <MagickWand/MagickWand.h>
#include <math.h>
#include <pthread.h>

static pthread_once_t once = PTHREAD_ONCE_INIT;

static int cpu_effect(MagickWand *image, double scale) {
    size_t w = MagickGetImageWidth(image), h = MagickGetImageHeight(image);
    double fit = fmin(1.0, 800.0 / fmax(w, h));
    size_t x = fmax(1, floor(w * fit + 0.5)), y = fmax(1, floor(h * fit + 0.5));
    if ((x != w || y != h) && !MagickResizeImage(image, x, y, UndefinedFilter))
        return 0;
    x = x / 2 ? x / 2 : 1;
    y = y / 2 ? y / 2 : 1;
    return MagickLiquidRescaleImage(image, x, y, (int)(scale / 2), 0) &&
           MagickLiquidRescaleImage(image, x * 3 / 2, y * 3 / 2, (int)scale, 0) &&
           MagickResizeImage(image, w, h, UndefinedFilter);
}

int magik_cpu_rgba(unsigned char *rgba, int w, int h, double scale) {
    pthread_once(&once, MagickWandGenesis);
    MagickWand *image = NewMagickWand();
    int ok = MagickConstituteImage(image, w, h, "RGBA", CharPixel, rgba) &&
             cpu_effect(image, scale) &&
             MagickExportImagePixels(image, 0, 0, w, h, "RGBA", CharPixel, rgba);
    DestroyMagickWand(image);
    return ok;
}

static int gpu_still(MagickWand *image, size_t w, size_t h, double scale) {
#if defined(MAGICKCORE_HDRI_SUPPORT) && MAGICKCORE_QUANTUM_DEPTH == 16
    Image *src = GetImageFromMagickWand(image);
    if (src->storage_class != DirectClass ||
        (src->colorspace != sRGBColorspace && src->colorspace != RGBColorspace))
        return 0;
    int capacity = 0, alpha = MagickGetImageAlphaChannel(image) != MagickFalse;
    MagikBatch *batch = magik_batch_open(w, h, 1, 1, alpha, &capacity);
    if (!batch)
        return 0;
    float *pixels = AcquireQuantumMemory(w * h, 4 * sizeof(float));
    int ok =
        pixels && MagickExportImagePixels(image, 0, 0, w, h, "RGBA", QuantumPixel, pixels) &&
        magik_batch_put(batch, 0, pixels) && magik_batch_run(batch, 1, scale) &&
        magik_batch_get(batch, 0, pixels) &&
        MagickImportImagePixels(image, 0, 0, w, h, alpha ? "RGBA" : "RGBP", QuantumPixel, pixels);
    RelinquishMagickMemory(pixels);
    magik_batch_close(batch);
    return ok;
#else
    return 0;
#endif
}

int magik_still(const char *path, const char *output, double scale) {
    pthread_once(&once, MagickWandGenesis);
    MagickWand *image = NewMagickWand();
    int used_gpu = 0;
    int ok = MagickReadImage(image, path) && MagickGetNumberImages(image) == 1 &&
             MagickAutoOrientImage(image);
    if (ok) {
        size_t w = MagickGetImageWidth(image), h = MagickGetImageHeight(image);
        used_gpu = (w >= 1000 || h >= 1000 || scale >= 6) && gpu_still(image, w, h, scale);
        ok = used_gpu || cpu_effect(image, scale);
    }
    if (ok)
        ok = MagickResetImagePage(image, "0x0+0+0") && MagickWriteImage(image, output);
    DestroyMagickWand(image);
    return ok ? (used_gpu ? 2 : 1) : 0;
}
