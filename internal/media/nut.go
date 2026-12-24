package media

/*
#cgo pkg-config: libavformat libavcodec libavutil
#include <libavformat/avformat.h>
#include <libavutil/error.h>
#include <stdio.h>

// NUT carries raw RGBA packets with individual timestamps into the existing
// H.264/audio encoder. Opening pipe:fd does not take ownership of the fd.
static int open_nut(AVFormatContext **ctx, int fd, int w, int h) {
    int ret = avformat_alloc_output_context2(ctx, NULL, "nut", NULL);
    if (ret < 0)
        return ret;
    AVStream *st = avformat_new_stream(*ctx, NULL);
    if (!st)
        return AVERROR(ENOMEM);
    st->time_base = (AVRational){1, 1000000};
    st->codecpar->codec_type = AVMEDIA_TYPE_VIDEO;
    st->codecpar->codec_id = AV_CODEC_ID_RAWVIDEO;
    st->codecpar->codec_tag = MKTAG('R', 'G', 'B', 'A');
    st->codecpar->format = AV_PIX_FMT_RGBA;
    st->codecpar->width = w;
    st->codecpar->height = h;
    char url[48];
    snprintf(url, sizeof(url), "pipe:%d", fd);
    ret = avio_open(&(*ctx)->pb, url, AVIO_FLAG_WRITE);
    if (ret < 0)
        return ret;
    AVDictionary *opts = NULL;
    av_dict_set(&opts, "write_index", "0", 0);
    ret = avformat_write_header(*ctx, &opts);
    av_dict_free(&opts);
    return ret;
}

static int write_rgba_packet(AVFormatContext *ctx, unsigned char *data, int size, int64_t us,
                             int64_t duration) {
    AVPacket packet = {0};
    packet.data = data;
    packet.size = size;
    packet.pts = packet.dts = us;
    packet.duration = duration;
    packet.flags = AV_PKT_FLAG_KEY;
    av_packet_rescale_ts(&packet, (AVRational){1, 1000000}, ctx->streams[0]->time_base);
    return av_write_frame(ctx, &packet);
}

static void close_nut(AVFormatContext *ctx) {
    if (!ctx)
        return;
    avio_closep(&ctx->pb);
    avformat_free_context(ctx);
}
*/
import "C"

import (
	"fmt"
	"os"
	"time"
)

func (d *FrameData) writeNUT(pipe *os.File, width, height int, p []byte, readFrame frameReader) error {
	var ctx *C.AVFormatContext
	ret := C.open_nut(&ctx, C.int(pipe.Fd()), C.int(width), C.int(height))
	defer C.close_nut(ctx)
	check := func(rc C.int) error {
		if rc >= 0 {
			return nil
		}
		var msg [C.AV_ERROR_MAX_STRING_SIZE]C.char
		C.av_strerror(rc, &msg[0], C.size_t(len(msg)))
		return fmt.Errorf("stream raw video: %s", C.GoString(&msg[0]))
	}
	if err := check(ret); err != nil {
		return err
	}
	var elapsed time.Duration
	for i, duration := range d.Durations {
		if i > 0 {
			w, h, next, err := readFrame(i)
			if err != nil {
				return err
			}
			if w != width || h != height {
				return fmt.Errorf("video canvas changed at frame %d", i)
			}
			p = next
		}
		if int64(len(p)) > 1<<31-1 {
			return fmt.Errorf("video frame exceeds maximum packet size")
		}
		if err := check(C.write_rgba_packet(ctx, (*C.uchar)(&p[0]), C.int(len(p)), C.int64_t(elapsed.Microseconds()), C.int64_t(duration.Microseconds()))); err != nil {
			return err
		}
		elapsed += duration
	}
	return check(C.av_write_trailer(ctx))
}
