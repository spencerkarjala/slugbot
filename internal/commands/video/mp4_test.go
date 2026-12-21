package video

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestPrepareMP4FitsLimit(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	dir := t.TempDir()
	source := filepath.Join(dir, "source.mp4")
	output := filepath.Join(dir, "video.mp4")
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24",
		"-t", "4", "-c:v", "libx264", "-qp", "0", source).Run())
	const limit int64 = 240000
	before, err := os.Stat(source)
	require.NoError(t, err)
	require.Greater(t, before.Size(), limit)
	require.NoError(t, prepareMP4(t.Context(), source, output, limit, nil))
	after, err := os.Stat(output)
	require.NoError(t, err)
	require.LessOrEqual(t, after.Size(), limit)
	frames, err := exec.Command("ffprobe", "-v", "error", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", output).Output()
	require.NoError(t, err)
	require.Equal(t, "96\n", string(frames))
	require.ErrorContains(t, prepareMP4(t.Context(), source, output, 1000, nil), "too long")
}
