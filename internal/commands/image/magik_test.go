package image

import (
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"slugbot/internal/cuda"
)

func TestMagikCUDARouting(t *testing.T) {
	dir, err := filepath.Abs("../../../tools/sim-gpu/target/magik-cuda")
	require.NoError(t, err)
	t.Setenv("SLUGBOT_MAGIK_CUDA_DIR", dir)
	native, err := cuda.OpenMagik()
	if err != nil {
		t.Skip(err)
	}
	for _, tc := range []struct {
		name, size string
		scale      float64
		gpu        bool
	}{
		{"high scale", "37x29", 6, true},
		{"small still", "37x29", 5.99, false},
		{"wide still", "1000x47", 2, true},
		{"tall still", "47x1000", 2, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			input, output := filepath.Join(dir, "input.png"), filepath.Join(dir, "out.png")
			require.NoError(t, exec.Command("magick", "-size", tc.size, "-seed", "7", "plasma:fractal", input).Run())
			gpu, err := native.Still(input, output, tc.scale)
			require.NoError(t, err)
			if tc.gpu && !gpu {
				if exec.Command("nvidia-smi", "-L").Run() != nil {
					t.Skip("CUDA device unavailable")
				}
			}
			require.Equal(t, tc.gpu, gpu)
		})
	}
}
