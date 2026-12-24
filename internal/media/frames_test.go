package media

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestRGBFrameEditsPreserveAnimation(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("FFmpeg required")
	}
	dir := t.TempDir()
	g := gif.GIF{Delay: []int{4, 12, 20}, LoopCount: 2}
	palette := color.Palette{color.Transparent, color.White}
	for i := range g.Delay {
		frame := image.NewPaletted(image.Rect(0, 0, 5, 3), palette)
		frame.SetColorIndex(i, 1, 1)
		g.Image = append(g.Image, frame)
		g.Disposal = append(g.Disposal, gif.DisposalBackground)
	}
	input := VideoFile{Kind: KindGif, WorkDir: dir, Path: filepath.Join(dir, "in.gif"), Output: filepath.Join(dir, "out.webp"), nativeAnimation: "gif"}
	f, err := os.Create(input.Path)
	require.NoError(t, err)
	require.NoError(t, gif.EncodeAll(f, &g))
	require.NoError(t, f.Close())

	err = input.EditRGBFrames(func(src, dst string, frame, total int) error {
		require.Equal(t, 3, total)
		source, err := readFramePNG(src)
		require.NoError(t, err)
		require.Equal(t, uint8(255), source.NRGBAAt(frame-1, 1).A)
		// Stand in for an RGB model that changes the size and drops alpha.
		edited := image.NewNRGBA(image.Rect(0, 0, 10, 6))
		for i := range edited.Pix {
			edited.Pix[i] = 255
		}
		return writeFramePNG(dst, edited)
	})
	require.NoError(t, err)

	result := VideoFile{Kind: KindGif, Path: input.Output, nativeAnimation: "webp"}
	decoded, err := result.decodeRGBA()
	require.NoError(t, err)
	defer decoded.Frames.Close()
	require.Equal(t, 3, decoded.Loops)
	require.Equal(t, []time.Duration{40 * time.Millisecond, 120 * time.Millisecond, 200 * time.Millisecond}, decoded.Durations)
	require.Equal(t, 10, decoded.Frames.Width)
	require.Equal(t, 6, decoded.Frames.Height)
	for i := range g.Delay {
		pixels, err := decoded.Frames.Frame(i)
		require.NoError(t, err)
		require.Equal(t, byte(255), pixels[(2*10+2*i)*4+3])
		require.Equal(t, byte(0), pixels[3])
	}
}

func TestRGBFrameEditsPreserveVideoTimingAndAudio(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("FFmpeg required")
	}
	dir := t.TempDir()
	video := VideoFile{Kind: KindVideo, WorkDir: dir, Path: filepath.Join(dir, "in.mp4"), Output: filepath.Join(dir, "out.mp4")}
	require.NoError(t, exec.Command("ffmpeg", "-v", "error",
		"-f", "lavfi", "-i", "color=black:s=32x16:r=10:d=0.3",
		"-f", "lavfi", "-i", "anullsrc=d=0.3", video.Path).Run())

	var calls []int
	err := video.EditRGBFrames(func(src, dst string, frame, total int) error {
		calls = append(calls, frame)
		require.Equal(t, 3, total)
		source, err := readFramePNG(src)
		require.NoError(t, err)
		require.Equal(t, image.Rect(0, 0, 32, 16), source.Bounds())
		edited := image.NewNRGBA(image.Rect(0, 0, 16, 16))
		for i := 0; i < len(edited.Pix); i += 4 {
			edited.Pix[i], edited.Pix[i+3] = byte(frame*70), 255
		}
		return writeFramePNG(dst, edited)
	})
	require.NoError(t, err)
	require.Equal(t, []int{1, 2, 3}, calls)
	result := VideoFile{Kind: KindVideo, Path: video.Output}
	decoded, err := result.decodeRGBA()
	require.NoError(t, err)
	defer decoded.Frames.Close()
	require.Equal(t, []time.Duration{100 * time.Millisecond, 100 * time.Millisecond, 100 * time.Millisecond}, decoded.Durations)
	require.Equal(t, 16, decoded.Frames.Width)
	for i := range calls {
		pixels, err := decoded.Frames.Frame(i)
		require.NoError(t, err)
		require.InDelta(t, (i+1)*70, pixels[0], 5)
	}
	audio, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", video.Output).Output()
	require.NoError(t, err)
	require.Equal(t, "aac\n", string(audio))
}

func TestRGBAFramesMemoryAndSpill(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	const size = 3 * 2 * 4
	for _, tc := range []struct{ n, slots int }{{2, 3}, {3, 3}, {4, 3}, {9, 3}, {3, 1}} {
		t.Run(fmt.Sprintf("%d frames in %d slots", tc.n, tc.slots), func(t *testing.T) {
			var input bytes.Buffer
			for i := 0; i < tc.n; i++ {
				fmt.Fprint(&input, "P7\nWIDTH 3\nHEIGHT 2\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n")
				input.Write(bytes.Repeat([]byte{byte(i)}, size))
			}
			s, err := readPAMFrames(&input, int64(tc.slots*size))
			require.NoError(t, err)
			defer s.Close()
			require.Equal(t, tc.n, s.Len())
			require.Equal(t, tc.n > tc.slots, s.spill != nil)
			require.Len(t, s.arena, tc.slots*size)
			for i := tc.n - 1; i >= 0; i-- {
				p, err := s.Frame(i)
				require.NoError(t, err)
				require.Equal(t, bytes.Repeat([]byte{byte(i)}, size), p)
				p[5] = byte(i + 60)
				require.NoError(t, s.Save(i, p))
			}
			for i := 0; i < tc.n; i++ {
				p, err := s.Frame(i)
				require.NoError(t, err)
				require.Equal(t, byte(i+60), p[5])
			}
			if s.spill != nil {
				st, err := s.spill.Stat()
				require.NoError(t, err)
				require.EqualValues(t, (tc.n-tc.slots+1)*size, st.Size())
			}
		})
	}
	_, err := newRGBAFrames(1000, 1000, 100)
	require.Error(t, err)
	_, err = readPAMFrames(bytes.NewBufferString("P7\nWIDTH 3\nHEIGHT 2\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\nx"), 64)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
}

func TestRGBAEncodeVariableFrameTimes(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("FFmpeg required")
	}
	dir := t.TempDir()
	t.Setenv("XDG_CACHE_HOME", dir)
	const w, h = 17, 11
	s, err := newRGBAFrames(w, h, w*h*4)
	require.NoError(t, err)
	defer s.Close()
	for i := 0; i < 3; i++ {
		require.NoError(t, s.appendFrame(bytes.NewReader(bytes.Repeat([]byte{byte(i * 60)}, w*h*4))))
	}
	// The original input supplies the audio stream for the MP4 output.
	source := filepath.Join(dir, "audio.wav")
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.2", source).Run())
	video := VideoFile{Path: source, Kind: KindVideo, WorkDir: dir, Output: filepath.Join(dir, "out.mp4")}
	require.NoError(t, video.Encode(FrameData{Frames: s, Durations: []time.Duration{17 * time.Millisecond, 73 * time.Millisecond, 41 * time.Millisecond}}))
	output, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=duration_time", "-of", "csv=p=0", video.Output).Output()
	require.NoError(t, err)
	require.Equal(t, "0.017000\n0.073000\n0.041000\n", string(output))
}
