package image

import (
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"slugbot/internal/media"
)

func TestMagikCUDARouting(t *testing.T) {
	if _, err := exec.LookPath("magick"); err != nil {
		t.Skip("ImageMagick is required to probe the input dimensions")
	}
	for _, tc := range []struct {
		name, size string
		scale      float64
		kind       media.Kind
		frames     int
		wantCUDA   bool
	}{
		{"small still", "999x999", 5.99, media.KindImage, 1, false},
		{"wide still", "1000x10", 2, media.KindImage, 1, true},
		{"tall still", "10x1000", 2, media.KindImage, 1, true},
		{"high scale", "10x10", 6, media.KindImage, 1, true},
		{"GIF", "10x10", 1, media.KindGif, 1, true},
		{"video", "10x10", 1, media.KindVideo, 1, true},
		{"multiple frames", "10x10", 1, media.KindImage, 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "input.miff")
			args := []string{"-size", tc.size}
			for range tc.frames {
				args = append(args, "xc:black")
			}
			require.NoError(t, exec.Command("magick", append(args, path)...).Run())
			f := &media.VideoFile{Path: path, Kind: tc.kind}
			require.Equal(t, tc.wantCUDA, prefersMagikCUDA(f, tc.scale))
		})
	}
}
