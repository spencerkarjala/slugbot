package media

import (
	"fmt"
	"image"
	"image/draw"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// Concat plays each input once in order. The first input owns the output file.
func Concat(first, second *VideoFile) (string, error) {
	frameEdit.Lock()
	defer frameEdit.Unlock()

	files := [2]*VideoFile{first, second}
	var parts [2]*FrameData
	var width, height int
	for i, file := range files {
		data, err := file.decodeRGBAWithBudget(frameMemoryBudget / 2)
		if err != nil {
			return "", fmt.Errorf("decode input %d: %w", i+1, err)
		}
		defer data.Frames.Close()
		if file.Kind == KindImage && len(data.Durations) == 1 {
			data.Durations[0] = stillFrameDuration
		}
		parts[i] = data
		width = max(width, data.Frames.Width)
		height = max(height, data.Frames.Height)
	}
	if int64(width) > frameMemoryBudget/4/int64(height) {
		return "", fmt.Errorf("combined canvas %dx%d exceeds the frame memory budget", width, height)
	}
	video := (first.Kind == KindVideo || second.Kind == KindVideo) &&
		first.Kind != KindGif && second.Kind != KindGif
	durations := slices.Concat(parts[0].Durations, parts[1].Durations)
	// Center smaller frames without stretching or cropping either source.
	// Reuse one canvas for padding and flatten alpha onto black for H.264.
	var canvas *image.NRGBA
	read := func(i int) (int, int, []byte, error) {
		part := parts[0]
		if i >= len(part.Durations) {
			i -= len(part.Durations)
			part = parts[1]
		}
		w, h, pixels, err := part.rgbaFrame(i)
		if err != nil {
			return 0, 0, nil, err
		}
		source := &image.NRGBA{Pix: pixels, Stride: w * 4, Rect: image.Rect(0, 0, w, h)}
		if w == width && h == height && (!video || source.Opaque()) {
			return w, h, pixels, nil
		}
		if canvas == nil {
			canvas = image.NewNRGBA(image.Rect(0, 0, width, height))
		}
		background, op := image.Transparent, draw.Src
		if video {
			background, op = image.Black, draw.Over
		}
		draw.Draw(canvas, canvas.Rect, background, image.Point{}, draw.Src)
		rect := source.Rect.Add(image.Pt((width-w)/2, (height-h)/2))
		draw.Draw(canvas, rect, source, image.Point{}, op)
		return width, height, canvas.Pix, nil
	}
	if !video {
		output := filepath.Join(first.WorkDir, "processed.webp")
		return output, encodeWebPSequence(output, durations, read)
	}
	args, err := concatStreams(files, parts)
	if err != nil {
		return "", err
	}
	output := filepath.Join(first.WorkDir, "processed.mp4")
	return output, encodeMP4(output, FrameData{Durations: durations}, read, args)
}

// The video stream comes from the timestamped frame pipe. Match each audio
// segment to its own frame timeline so missing or short audio cannot shift
// the sound of the next clip.
func concatStreams(files [2]*VideoFile, parts [2]*FrameData) ([]string, error) {
	var args, filters []string
	input := 0
	for i, file := range files {
		source := "anullsrc=r=48000:cl=stereo"
		if file.Kind == KindVideo {
			out, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "a:0",
				"-show_entries", "stream=index", "-of", "csv=p=0", file.Path).Output()
			if err != nil {
				return nil, fmt.Errorf("inspect audio of input %d: %w", i+1, err)
			}
			if len(out) != 0 {
				input++
				args = append(args, "-i", file.Path)
				source = fmt.Sprintf("[%d:a:0]aformat=sample_rates=48000:channel_layouts=stereo", input)
			}
		}
		var duration time.Duration
		for _, d := range parts[i].Durations {
			duration += d
		}
		filters = append(filters, fmt.Sprintf("%s,asetpts=PTS-STARTPTS,apad,atrim=duration=%.6f[a%d]", source, duration.Seconds(), i))
	}
	if input == 0 {
		return []string{"-map", "0:v:0"}, nil
	}
	filters = append(filters, "[a0][a1]concat=n=2:v=0:a=1[audio]")
	return append(args, "-filter_complex", strings.Join(filters, ";"), "-map", "0:v:0", "-map", "[audio]"), nil
}
