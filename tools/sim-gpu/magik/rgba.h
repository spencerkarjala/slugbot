#pragma once
#ifdef __cplusplus
extern "C" {
#endif
typedef struct MagikBatch MagikBatch;
// Input/output are tightly packed straight RGBA8, or RGBA float in Q16 sample
// units for high-precision still codecs. All entry points are synchronous.
MagikBatch *magik_batch_open(int width, int height, int requested, int quantum, int alpha,
                             int *capacity);
int magik_batch_put(MagikBatch *b, int slot, const void *pixels);
int magik_batch_run(MagikBatch *b, int count, double scale);
int magik_batch_get(MagikBatch *b, int slot, void *pixels);
void magik_batch_close(MagikBatch *b);
int magik_still(const char *input, const char *output, double scale);
#ifdef __cplusplus
}
#endif
