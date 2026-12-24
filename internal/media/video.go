package media

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"time"
)

// VideoFile keeps the downloaded media separate from its Discord presentation.
// A video-backed GIF has KindGif, even when its source is an MP4.
type VideoFile struct {
	Path, WorkDir, Output string
	Kind                  Kind
	nativeAnimation       string
	data                  *FrameData
}

// FrameData contains full-canvas RGBA frames in presentation order. Frames
// supplies resident or paged pixels; Dir supplies PAM files for CLI helpers.
// Durations are independent of the frame files so effects can edit either.
type FrameData struct {
	Frames    *RGBAFrames
	Dir       string
	Durations []time.Duration
	Loops     int // total plays, or zero to loop forever
}

func OpenVideoFile(c Candidate) (*VideoFile, func(), error) {
	path, remove, err := Download(c)
	if err != nil {
		return nil, nil, err
	}
	dir, err := os.MkdirTemp("", "sim-frames-*")
	if err != nil {
		remove()
		return nil, nil, err
	}
	cleanup := func() {
		remove()
		os.RemoveAll(dir)
	}
	kind := c.Kind
	format := animationFormat(path)
	if kind == KindImage && format != "" {
		kind = KindGif
	}
	ext := filepath.Ext(path)
	switch kind {
	case KindGif:
		ext = ".webp"
	case KindVideo:
		ext = ".mp4"
	}
	return &VideoFile{
		Path: path, WorkDir: dir, Output: filepath.Join(dir, "processed"+ext),
		Kind: kind, nativeAnimation: format,
	}, cleanup, nil
}

// A GIFV URL can name a GIF while serving video bytes. Only apply native
// animation decoder options when the downloaded bytes match that format.
func animationFormat(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	var header [21]byte
	if _, err := io.ReadFull(f, header[:]); err != nil {
		return ""
	}
	switch {
	case string(header[:6]) == "GIF89a" || string(header[:6]) == "GIF87a":
		return "gif"
	case string(header[:4]) == "RIFF" && string(header[8:16]) == "WEBPVP8X" && header[20]&2 != 0:
		return "webp"
	case filepath.Ext(path) == ".apng" && string(header[1:4]) == "PNG":
		return "apng"
	}
	return ""
}

func (v *VideoFile) decodeCommand(outputs string) *exec.Cmd {
	args := []string{"-nostdin", "-v", "error", "-y"}
	switch v.nativeAnimation {
	case "gif":
		args = append(args, "-min_delay", "0")
	case "webp":
		// FFmpeg's threaded animated WebP decoder can silently produce
		// green blocks. Limit the input decoder only, before -i.
		args = append(args, "-threads", "1")
	}
	args = append(args, "-i", v.Path, "-map", "0:v:0", "-c:v", "pam", "-pix_fmt", "rgba", "-fps_mode", "passthrough", "-enc_time_base", "1:1000000", "-f", "tee", outputs)
	return exec.Command("ffmpeg", args...)
}

// GetData decodes once per command, including across CUDA-to-CPU retries.
func (v *VideoFile) GetData() (*FrameData, error) {
	if v.data != nil {
		return v.data, nil
	}
	dir := filepath.Join(v.WorkDir, "source")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return nil, err
	}
	cmd := v.decodeCommand("[f=image2:start_number=0]frame-%08d.pam|[f=framecrc]pipe:1")
	cmd.Dir = dir
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("decode animation frames: %w: %s", err, stderr.String())
	}
	data := &FrameData{Dir: dir}
	data.Durations, err = frameDurations(bytes.NewReader(out))
	if err != nil {
		return nil, err
	}
	data.Loops, err = v.loopCount()
	if err != nil {
		return nil, err
	}
	v.data = data
	return data, nil
}

const stillFrameDuration = 50 * time.Millisecond

// ConvertToGIF uses the same animated WebP presentation as Discord GIFs.
func (v *VideoFile) ConvertToGIF() error {
	return v.withRGBAFrames(func(data *FrameData) error {
		if v.Kind == KindImage && len(data.Durations) == 1 {
			data.Durations[0] = stillFrameDuration
		}
		v.Kind = KindGif
		return v.Encode(*data)
	})
}

// Encode writes the final attachment from edited frames, without a palette or video intermediate.
func (v *VideoFile) Encode(data FrameData) error {
	return v.encodeFrames(data, data.rgbaFrame)
}

type frameReader func(int) (width, height int, pixels []byte, err error)

// Read each frame once in order so the editor can resize frames without
// storing a second decoded copy of the clip.
func (v *VideoFile) encodeFrames(data FrameData, readFrame frameReader) error {
	n := len(data.Durations)
	if n == 0 {
		return fmt.Errorf("cannot encode an empty animation")
	}
	if v.Kind != KindVideo {
		v.Output = filepath.Join(v.WorkDir, "processed.webp")
		return encodeWebP(v.Output, data.Durations, data.Loops, readFrame)
	}
	return encodeMP4(v.Output, data, readFrame, []string{"-i", v.Path, "-map", "0:v:0", "-map", "1:a?"})
}

func encodeMP4(output string, data FrameData, readFrame frameReader, streamArgs []string) error {
	n := len(data.Durations)
	var total time.Duration
	for _, duration := range data.Durations {
		total += duration
	}
	w, h, first, err := readFrame(0)
	if err != nil {
		return err
	}
	args := []string{"-nostdin", "-v", "error", "-y", "-f", "nut", "-i", "pipe:0"}
	pix := "yuv420p"
	// 4:4:4 permits exact odd dimensions for effects such as resize.
	if w%2 != 0 || h%2 != 0 {
		pix = "yuv444p"
	}
	args = append(args, streamArgs...)
	args = append(args, "-c:a", "aac",
		"-c:v", "libx264", "-pix_fmt", pix, "-bf", "0", "-movflags", "+faststart", "-t", fmt.Sprintf("%.6f", total.Seconds()))
	// The final frame has no following timestamp to delimit its encoded packet.
	last := max(1, data.Durations[n-1].Round(time.Microsecond).Microseconds())
	args = append(args, "-fps_mode", "passthrough", "-enc_time_base", "1:1000000",
		"-bsf:v", fmt.Sprintf("setts=duration=if(eq(N\\,%d)\\,%d\\,DURATION)", n-1, last), output)
	cmd := exec.Command("ffmpeg", args...)
	var log bytes.Buffer
	cmd.Stderr = &log
	reader, writer, err := os.Pipe()
	if err != nil {
		return err
	}
	cmd.Stdin = reader
	err = cmd.Start()
	reader.Close()
	if err != nil {
		writer.Close()
		return err
	}
	err = data.writeNUT(writer, w, h, first, readFrame)
	writer.Close()
	if waitErr := cmd.Wait(); waitErr != nil {
		return errors.Join(err, fmt.Errorf("encode animation: %w: %s", waitErr, log.String()))
	}
	return err
}
