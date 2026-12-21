package image

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"os/exec"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/cuda"
	"slugbot/internal/io/slog"
	"slugbot/internal/magik"
	"slugbot/internal/media"
)

type MagikCommand struct {
	commands.Command
}

func (c *MagikCommand) Usage() string {
	return "Usage: `.sim magik [-scale <1–10>] [-tr | -ssm | -3d]`\n" +
		"Scale controls seam-carving strength (default 2.0). For animations, choose at most one mode.\n" +
		"`-tr` favors the previous frame’s seams. `-ssm` uses one shared seam map. `-3d` links seams across neighboring frames."
}

func (c *MagikCommand) options() (float64, magik.Mode, error) {
	if c.Session == nil || c.Message == nil || c.Message.Message == nil {
		return 0, "", errors.New("invalid session or message")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || args[0] != ".sim" || args[1] != "magik" {
		return 0, "", errors.New(c.Usage())
	}
	scale := 2.0
	var mode magik.Mode
	var seenScale bool
	for i := 2; i < len(args); i++ {
		switch args[i] {
		case "-scale", "--scale":
			i++
			if seenScale || i == len(args) {
				return 0, "", errors.New(c.Usage())
			}
			value, err := strconv.ParseFloat(args[i], 64)
			if err != nil || math.IsNaN(value) || value < 1 || value > 10 {
				return 0, "", errors.New(c.Usage())
			}
			scale, seenScale = value, true
		case "-tr", "--tr", "-ssm", "--ssm", "-3d", "--3d":
			if mode != "" {
				return 0, "", errors.New(c.Usage())
			}
			mode = magik.Mode(strings.TrimLeft(args[i], "-"))
		default:
			return 0, "", errors.New(c.Usage())
		}
	}
	return scale, mode, nil
}

func (c *MagikCommand) Validate() error {
	_, _, err := c.options()
	return err
}

func (c *MagikCommand) Apply() error {
	scale, mode, err := c.options()
	if err != nil {
		return err
	}
	return applyVisual(&c.Command, "magik", func(f *media.VideoFile) (*media.FrameData, error) {
		if mode != "" && f.Kind != media.KindImage {
			return nil, f.EditRGBA(func(s *media.RGBAFrames) error {
				return magik.Carve(s, scale, mode)
			})
		}
		return independentMagik(f, scale)
	})
}

// CPU compatibility for installations without the optional native library.
func magikCPUArgs(scale float64) []string {
	shrink := "%[fx:max(1,floor(w/2))]x%[fx:max(1,floor(h/2))]+" + strconv.Itoa(int(scale/2)) + "+0!"
	grow := "%[fx:floor(w*1.5)]x%[fx:floor(h*1.5)]+" + strconv.FormatFloat(scale, 'f', -1, 64) + "+0!"
	return []string{"-set", "option:magik-original-size", "%wx%h!", "-resize", "800x800>", "-liquid-rescale", shrink, "-liquid-rescale", grow, "-resize", "%[option:magik-original-size]"}
}

func independentMagik(f *media.VideoFile, scale float64) (*media.FrameData, error) {
	native, err := cuda.OpenMagik()
	if f.Kind == media.KindImage {
		if err == nil {
			if _, err = native.Still(f.Path, f.Output, scale); err == nil {
				return nil, nil
			}
		}
		return runMagick(f, []string{"MAGICK_OCL_DEVICE=false"}, magikCPUArgs(scale)...)
	}
	if err == nil {
		err = f.EditRGBA(func(s *media.RGBAFrames) error { return native.Frames(s, scale) })
		if !errors.Is(err, cuda.ErrDevice) {
			return nil, err
		}
		slog.Warn("Retrying magik from the original input on CPU:", err)
		if native.HasCPU() {
			return nil, f.EditRGBA(func(s *media.RGBAFrames) error { return native.CPUFrames(s, scale) })
		}
	}
	return nil, f.EditRGBA(func(s *media.RGBAFrames) error {
		args := []string{"-size", fmt.Sprintf("%dx%d", s.Width, s.Height), "-depth", "8", "rgba:-"}
		args = append(args, magikCPUArgs(scale)...)
		args = append(args, "-depth", "8", "rgba:-")
		return s.Transform(func(p []byte) error {
			cmd := exec.Command("magick", args...)
			cmd.Env = append(cmd.Environ(), "MAGICK_OCL_DEVICE=false")
			in, err := cmd.StdinPipe()
			if err != nil {
				return err
			}
			out, err := cmd.StdoutPipe()
			if err != nil {
				in.Close()
				return err
			}
			var log bytes.Buffer
			cmd.Stderr = &log
			if err = cmd.Start(); err != nil {
				in.Close()
				out.Close()
				return err
			}
			// Finish sending this single frame before reusing its storage for output.
			_, err = in.Write(p)
			in.Close()
			if err == nil {
				_, err = io.ReadFull(out, p)
			}
			out.Close()
			if waitErr := cmd.Wait(); waitErr != nil {
				return fmt.Errorf("CPU magik: %w: %s", waitErr, log.String())
			}
			return err
		})
	})
}
