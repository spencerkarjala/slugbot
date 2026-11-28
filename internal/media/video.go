package media

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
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

// FrameData contains numbered, full-canvas RGBA PAM files in presentation order.
// Durations are independent of the frame files so effects can edit either.
type FrameData struct {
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

// GetData decodes once per command, including across CUDA-to-CPU retries.
func (v *VideoFile) GetData() (*FrameData, error) {
	if v.data != nil {
		return v.data, nil
	}
	dir := filepath.Join(v.WorkDir, "source")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return nil, err
	}
	args := []string{"-nostdin", "-v", "error", "-y"}
	if v.nativeAnimation == "gif" {
		args = append(args, "-min_delay", "0")
	}
	args = append(args, "-i", v.Path, "-map", "0:v:0", "-c:v", "pam", "-pix_fmt", "rgba",
		"-fps_mode", "passthrough", "-enc_time_base", "1:1000000", "-f", "tee",
		"[f=image2:start_number=0]frame-%08d.pam|[f=framecrc]pipe:1")
	cmd := exec.Command("ffmpeg", args...)
	cmd.Dir = dir
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("decode animation frames: %w: %s", err, stderr.String())
	}
	data := &FrameData{Dir: dir}
	var prevPTS int64
	for line := range strings.Lines(string(out)) {
		if strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Split(line, ",")
		if len(fields) < 4 {
			return nil, fmt.Errorf("invalid FFmpeg frame record %q", line)
		}
		pts, e1 := strconv.ParseInt(strings.TrimSpace(fields[2]), 10, 64)
		duration, e2 := strconv.ParseInt(strings.TrimSpace(fields[3]), 10, 64)
		if e1 != nil || e2 != nil {
			return nil, fmt.Errorf("invalid FFmpeg timestamps in %q", line)
		}
		if n := len(data.Durations); n > 0 {
			if pts <= prevPTS {
				return nil, fmt.Errorf("out-of-order video timestamp %d", pts)
			}
			data.Durations[n-1] = time.Duration(pts-prevPTS) * time.Microsecond
		}
		data.Durations = append(data.Durations, time.Duration(duration)*time.Microsecond)
		prevPTS = pts
	}
	if len(data.Durations) == 0 {
		return nil, fmt.Errorf("no video frames found")
	}
	if v.Kind == KindGif && v.nativeAnimation != "" {
		// ImageMagick reports total plays for both GIF and WebP. A missing loop extension means play once.
		meta, err := exec.Command("magick", "identify", "-ping", "-verbose", v.Path+"[0]").Output()
		if err != nil {
			return nil, fmt.Errorf("read animation loop count: %w", err)
		}
		data.Loops = 1
		for line := range strings.Lines(string(meta)) {
			if value, ok := strings.CutPrefix(strings.TrimSpace(line), "Iterations: "); ok {
				data.Loops, err = strconv.Atoi(value)
				if err != nil {
					return nil, err
				}
				break
			}
		}
	}
	v.data = data
	return data, nil
}

// Encode writes the final attachment from edited frames, without a palette or video intermediate.
func (v *VideoFile) Encode(data FrameData) error {
	n := len(data.Durations)
	if n == 0 {
		return fmt.Errorf("cannot encode an empty animation")
	}
	if v.Kind != KindVideo {
		v.Output = filepath.Join(v.WorkDir, "processed.webp")
		return encodeWebP(data, v.Output)
	}
	var list strings.Builder
	list.WriteString("ffconcat version 1.0\n")
	var total time.Duration
	for i, duration := range data.Durations {
		fmt.Fprintf(&list, "file frame-%08d.pam\noption framerate 1000000\nduration %.6f\n", i, duration.Seconds())
		total += duration
	}
	manifest := filepath.Join(data.Dir, "timing.ffconcat")
	if err := os.WriteFile(manifest, []byte(list.String()), 0600); err != nil {
		return err
	}
	args := []string{"-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", manifest}
	pix := "yuv420p"
	// 4:4:4 permits exact odd dimensions for effects such as resize.
	probe, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", filepath.Join(data.Dir, "frame-00000000.pam")).Output()
	if err != nil {
		return fmt.Errorf("read edited frame dimensions: %w", err)
	}
	var w, h int
	if _, err = fmt.Sscanf(string(probe), "%d,%d", &w, &h); err != nil {
		return err
	}
	if w%2 != 0 || h%2 != 0 {
		pix = "yuv444p"
	}
	args = append(args, "-i", v.Path, "-map", "0:v:0", "-map", "1:a?", "-c:a", "aac",
		"-c:v", "libx264", "-pix_fmt", pix, "-bf", "0", "-movflags", "+faststart", "-t", fmt.Sprintf("%.6f", total.Seconds()))
	// The concat demuxer places each frame by its timestamp. The final frame has
	// no following timestamp, so give its encoded packet its actual duration.
	last := max(1, data.Durations[n-1].Round(time.Microsecond).Microseconds())
	args = append(args, "-fps_mode", "passthrough", "-enc_time_base", "1:1000000",
		"-bsf:v", fmt.Sprintf("setts=duration=if(eq(N\\,%d)\\,%d\\,DURATION)", n-1, last), v.Output)
	if log, err := exec.Command("ffmpeg", args...).CombinedOutput(); err != nil {
		return fmt.Errorf("encode animation: %w: %s", err, log)
	}
	return nil
}

// Use full RGBA frames and millisecond delays. ImageMagick's animation writer
// handles transparent frame replacement and WebP's loop metadata.
func encodeWebP(data FrameData, output string) error {
	var script strings.Builder
	var elapsed time.Duration
	for i, duration := range data.Durations {
		start := elapsed.Round(time.Millisecond)
		elapsed += duration
		delay := (elapsed.Round(time.Millisecond) - start).Milliseconds()
		fmt.Fprintf(&script, "-delay %dx1000 frame-%08d.pam\n", delay, i)
	}
	fmt.Fprintf(&script, "-loop %d -quality 80 -write webp:-\n", data.Loops)
	file, err := os.Create(output)
	if err != nil {
		return err
	}
	cmd := exec.Command("magick", "-script", "-")
	cmd.Dir = data.Dir
	cmd.Stdin = strings.NewReader(script.String())
	cmd.Stdout = file
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	err = cmd.Run()
	closeErr := file.Close()
	if err != nil {
		return fmt.Errorf("encode animated WebP: %w: %s", err, stderr.String())
	}
	return closeErr
}
