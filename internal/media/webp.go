package media

/*
#cgo pkg-config: libwebp libwebpmux
#include <webp/encode.h>
#include <webp/mux.h>

static int addRGBA(WebPAnimEncoder *enc, const WebPConfig *config, const uint8_t *pixels,
                   int width, int height, int timestamp) {
	WebPPicture pic;
	if (!WebPPictureInit(&pic)) return 0;
	pic.use_argb = 1;
	pic.width = width;
	pic.height = height;
	int ok = WebPPictureImportRGBA(&pic, pixels, width * 4) &&
	         WebPAnimEncoderAdd(enc, &pic, timestamp, config);
	WebPPictureFree(&pic);
	return ok;
}
*/
import "C"

import (
	"fmt"
	"os"
	"time"
	"unsafe"
)

func encodeWebP(output string, durations []time.Duration, loops int, readFrame func(int) (int, int, []byte, error)) error {
	var config C.WebPConfig
	var options C.WebPAnimEncoderOptions
	if C.WebPConfigInit(&config) == 0 || C.WebPAnimEncoderOptionsInit(&options) == 0 {
		return fmt.Errorf("incompatible libwebp encoder version")
	}
	config.quality = 80
	options.anim_params.loop_count = C.int(loops)

	var enc *C.WebPAnimEncoder
	var elapsed time.Duration
	for i, duration := range durations {
		width, height, pixels, err := readFrame(i)
		if err != nil {
			return err
		}
		if width > C.WEBP_MAX_DIMENSION || height > C.WEBP_MAX_DIMENSION {
			return fmt.Errorf("frame %d exceeds WebP canvas limits: %dx%d", i, width, height)
		}
		if i == 0 {
			enc = C.WebPAnimEncoderNew(C.int(width), C.int(height), &options)
			if enc == nil {
				return fmt.Errorf("could not create WebP animation encoder for %dx%d", width, height)
			}
			defer C.WebPAnimEncoderDelete(enc)
		}
		// Round absolute timestamps so fractional frame delays do not accumulate drift.
		start := elapsed.Round(time.Millisecond).Milliseconds()
		elapsed += duration
		delay := elapsed.Round(time.Millisecond).Milliseconds() - start
		if duration < 0 || delay > maxWebPFrameMS {
			return fmt.Errorf("WebP frame %d duration is out of range: %v", i, duration)
		}
		if C.addRGBA(enc, &config, (*C.uint8_t)(&pixels[0]), C.int(width), C.int(height), C.int(start)) == 0 {
			return fmt.Errorf("encode WebP frame %d: %s", i, C.GoString(C.WebPAnimEncoderGetError(enc)))
		}
	}
	var result C.WebPData
	defer C.WebPDataClear(&result)
	end := elapsed.Round(time.Millisecond).Milliseconds()
	if C.WebPAnimEncoderAdd(enc, nil, C.int(end), nil) == 0 || C.WebPAnimEncoderAssemble(enc, &result) == 0 {
		return fmt.Errorf("finish WebP animation: %s", C.GoString(C.WebPAnimEncoderGetError(enc)))
	}
	return os.WriteFile(output, unsafe.Slice((*byte)(unsafe.Pointer(result.bytes)), int(result.size)), 0600)
}
