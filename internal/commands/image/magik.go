package image

import (
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"slugbot/internal/commands"
	"slugbot/internal/io/slog"
	"slugbot/internal/media"
)

type MagikCommand struct {
	commands.Command
}

// Concurrent Discord requests share one magik VRAM budget.
var magikCUDA sync.Mutex

func (c *MagikCommand) Usage() string {
	return "Usage: `.sim magik [-scale <1–10>]`\nScale controls the seam-carving strength (default 2.0)."
}

func (c *MagikCommand) scale() (float64, error) {
	if c.Session == nil || c.Message == nil || c.Message.Message == nil {
		return 0, errors.New("invalid session or message")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || args[0] != ".sim" || args[1] != "magik" {
		return 0, errors.New(c.Usage())
	}
	if len(args) == 2 {
		return 2.0, nil
	}
	if len(args) != 4 || (args[2] != "-scale" && args[2] != "--scale") {
		return 0, errors.New(c.Usage())
	}
	scale, err := strconv.ParseFloat(args[3], 64)
	if err != nil || math.IsNaN(scale) || scale < 1 || scale > 10 {
		return 0, errors.New(c.Usage())
	}
	return scale, nil
}

func (c *MagikCommand) Validate() error {
	_, err := c.scale()
	return err
}

func (c *MagikCommand) Apply() error {
	scale, err := c.scale()
	if err != nil {
		return err
	}
	return applyVisual(&c.Command, "magik", func(f *media.VideoFile) (*media.FrameData, error) {
		return magik(f, scale)
	})
}

func prefersMagikCUDA(f *media.VideoFile, scale float64) bool {
	if f.Kind != media.KindImage || scale >= 6 {
		return true
	}
	// Read original dimensions and frame count before the 800-pixel working resize.
	header, err := exec.Command("magick", "identify", "-ping", "-format", "%w %h %n\n", f.Path).Output()
	if err != nil {
		return false
	}
	var width, height, frames int
	_, err = fmt.Sscan(string(header), &width, &height, &frames)
	return err == nil && (frames > 1 || width >= 1000 || height >= 1000)
}

func magikCUDAEnv() []string {
	dir := os.Getenv("SLUGBOT_MAGIK_CUDA_DIR")
	if dir == "" {
		dir = "tools/sim-gpu/target/magik-cuda"
	}
	dir, err := filepath.Abs(dir)
	if err != nil {
		return nil
	}
	if _, err := os.Stat(filepath.Join(dir, "slugmagik.la")); err != nil {
		return nil
	}
	libraryPath := dir
	if inherited := os.Getenv("LD_LIBRARY_PATH"); inherited != "" {
		libraryPath += string(os.PathListSeparator) + inherited
	}
	return []string{"LD_LIBRARY_PATH=" + libraryPath, "MAGICK_FILTER_MODULE_PATH=" + dir}
}

func magik(f *media.VideoFile, scale float64) (*media.FrameData, error) {
	scaleArg := strconv.FormatFloat(scale, 'f', -1, 64)
	run := func(env []string, carve ...string) (*media.FrameData, error) {
		args := []string{"-set", "option:magik-original-size", "%wx%h!", "-resize", "800x800>"}
		args = append(args, carve...)
		args = append(args, "-resize", "%[option:magik-original-size]")
		// Keep ImageMagick's resizes on the CPU so only the CUDA filter allocates VRAM.
		return runMagick(f, append(env, "MAGICK_OCL_DEVICE=false"), args...)
	}
	if env := magikCUDAEnv(); env != nil && prefersMagikCUDA(f, scale) {
		magikCUDA.Lock()
		frames, err := run(env, "-process", "slugmagik "+scaleArg)
		magikCUDA.Unlock()
		if err == nil {
			return frames, nil
		}
		slog.Warn("CUDA magik failed, retrying on CPU:", err)
	}
	// Geometry offsets set the maximum sideways seam step and zero rigidity.
	shrink := "%[fx:max(1,floor(w/2))]x%[fx:max(1,floor(h/2))]+" + strconv.Itoa(int(scale/2)) + "+0!"
	grow := "%[fx:floor(w*1.5)]x%[fx:floor(h*1.5)]+" + scaleArg + "+0!"
	return run(nil, "-liquid-rescale", shrink, "-liquid-rescale", grow)
}
