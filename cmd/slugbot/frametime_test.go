package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestFrametimeMP4Presentation(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "source.mp4")
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i",
		"testsrc=size=64x48:rate=5", "-frames:v", "3", "-c:v", "mpeg4", src).Run())
	clip, err := os.ReadFile(src)
	require.NoError(t, err)

	// A GIF-style attachment can serve the exact same MP4 bytes as a video upload.
	animation := runImageCommand(t, ".sim frametime 1", "clip.gif", "processed.webp", clip)
	checkWebP(t, animation, 64, 48, 0, []float64{0.011, 0.011, 0.011})
	video := runImageCommand(t, ".sim frametime 1", "clip.mp4", "processed.mp4", clip)
	out := filepath.Join(dir, "edited.mp4")
	require.NoError(t, os.WriteFile(out, video, 0600))
	durations, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "v:0",
		"-show_entries", "packet=duration_time", "-of", "csv=p=0", out).Output()
	require.NoError(t, err)
	require.Equal(t, "0.001000\n0.001000\n0.001000\n", string(durations))
}
