package media

/*
#cgo pkg-config: libwebp libwebpmux
#include <webp/decode.h>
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

static WebPMuxError pushRGBA(WebPMux *mux, const uint8_t *pixels, int width,
                             int height, int duration, float quality) {
	uint8_t *bytes = NULL;
	size_t size = WebPEncodeRGBA(pixels, width, height, width * 4, quality, &bytes);
	if (!size) return WEBP_MUX_BAD_DATA;
	WebPMuxFrameInfo frame = {
		.bitstream = {bytes, size}, .duration = duration,
		.id = WEBP_CHUNK_ANMF, .blend_method = WEBP_MUX_NO_BLEND
	};
	WebPMuxError err = WebPMuxPushFrame(mux, &frame, 1);
	WebPFree(bytes);
	return err;
}
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"os"
	"time"
	"unsafe"
)

const webPQuality = 80

// Round absolute timestamps so fractional frame delays do not accumulate drift.
func webPFrameTiming(i int, elapsed, duration time.Duration) (start, delay int64, err error) {
	start = elapsed.Round(time.Millisecond).Milliseconds()
	delay = (elapsed + duration).Round(time.Millisecond).Milliseconds() - start
	if duration < 0 || delay > maxWebPFrameMS {
		return 0, 0, fmt.Errorf("WebP frame %d duration is out of range: %v", i, duration)
	}
	return start, delay, nil
}

// WebPAnimEncoder merges identical frames. Concat needs one frame per input
// frame, including at the join, so mux each full canvas independently.
func encodeWebPSequence(output string, durations []time.Duration, readFrame frameReader) error {
	mux := C.WebPMuxNew()
	if mux == nil {
		return fmt.Errorf("could not create WebP muxer")
	}
	defer C.WebPMuxDelete(mux)
	var params C.WebPMuxAnimParams // transparent background, loop forever
	if C.WebPMuxSetAnimationParams(mux, &params) != C.WEBP_MUX_OK {
		return fmt.Errorf("could not set WebP animation parameters")
	}
	var elapsed time.Duration
	for i, duration := range durations {
		width, height, pixels, err := readFrame(i)
		if err != nil {
			return err
		}
		if width > C.WEBP_MAX_DIMENSION || height > C.WEBP_MAX_DIMENSION {
			return fmt.Errorf("frame %d exceeds WebP canvas limits: %dx%d", i, width, height)
		}
		_, delay, err := webPFrameTiming(i, elapsed, duration)
		if err != nil {
			return err
		}
		if status := C.pushRGBA(mux, (*C.uint8_t)(&pixels[0]), C.int(width), C.int(height), C.int(delay), webPQuality); status != C.WEBP_MUX_OK {
			return fmt.Errorf("encode WebP frame %d: mux error %d", i, status)
		}
		elapsed += duration
	}
	var result C.WebPData
	defer C.WebPDataClear(&result)
	if status := C.WebPMuxAssemble(mux, &result); status != C.WEBP_MUX_OK {
		return fmt.Errorf("assemble WebP frames: mux error %d", status)
	}
	return os.WriteFile(output, unsafe.Slice((*byte)(unsafe.Pointer(result.bytes)), int(result.size)), 0600)
}

func encodeWebP(output string, durations []time.Duration, loops int, readFrame frameReader) error {
	var config C.WebPConfig
	var options C.WebPAnimEncoderOptions
	if C.WebPConfigInit(&config) == 0 || C.WebPAnimEncoderOptionsInit(&options) == 0 {
		return fmt.Errorf("incompatible libwebp encoder version")
	}
	config.quality = webPQuality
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
		start, _, err := webPFrameTiming(i, elapsed, duration)
		if err != nil {
			return err
		}
		elapsed += duration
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
	data := unsafe.Slice((*byte)(unsafe.Pointer(result.bytes)), int(result.size))
	var features C.WebPBitstreamFeatures
	if C.WebPGetFeatures(result.bytes, result.size, &features) != C.VP8_STATUS_OK {
		return fmt.Errorf("invalid encoded WebP")
	}
	if features.has_animation == 0 {
		data = singleFrameWebP(data, int(features.width), int(features.height), features.has_alpha != 0, loops, end)
	}
	return os.WriteFile(output, data, 0600)
}

// libwebp collapses one frame (or identical frames) to a still. Wrap its
// encoded pixels in one ANMF so subsequent commands can recognize and retime it.
func singleFrameWebP(still []byte, width, height int, alpha bool, loops int, ms int64) []byte {
	// Keep the ALPH and VP8/VP8L chunks, replacing any extended canvas header.
	pixels := still[12:]
	if string(pixels[:4]) == "VP8X" {
		pixels = pixels[8+10:]
	}
	flags := byte(0x02) // animation
	if alpha {
		flags |= 0x10
	}
	append24 := func(b []byte, n int) []byte {
		return append(b, byte(n), byte(n>>8), byte(n>>16))
	}
	size := append24(append24(nil, width-1), height-1)
	out := []byte("RIFF\x00\x00\x00\x00WEBP")
	chunk := func(name string, length int) {
		out = append(out, name...)
		out = binary.LittleEndian.AppendUint32(out, uint32(length))
	}
	chunk("VP8X", 10)
	out = append(out, flags, 0, 0, 0)
	out = append(out, size...)
	chunk("ANIM", 6)
	out = binary.LittleEndian.AppendUint32(out, 0) // transparent background
	out = binary.LittleEndian.AppendUint16(out, uint16(loops))
	chunk("ANMF", 16+len(pixels))
	out = append(out, 0, 0, 0, 0, 0, 0) // origin
	out = append(out, size...)
	out = append24(out, int(min(ms, maxWebPFrameMS)))
	out = append(out, 2) // replace the canvas without blending
	out = append(out, pixels...)
	binary.LittleEndian.PutUint32(out[4:], uint32(len(out)-8))
	return out
}
