package image

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

type InverseBarrelDistortCommand struct {
	commands.Command
}

func (c *InverseBarrelDistortCommand) Usage() string {
	return "Usage: `.sim ibarrel <A> <B> <C> <D>`"
}

func (c *InverseBarrelDistortCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}

	args := strings.Fields(c.Message.Content)

	if len(args) != 6 {
		return errors.New(c.Usage())
	}

	if args[1] != "ibarrel" {
		return errors.New(c.Usage())
	}

	for i := 2; i < 6; i++ {
		if _, err := strconv.ParseFloat(args[i], 64); err != nil {
			return errors.New(c.Usage())
		}
	}

	return nil
}

func (cmd *InverseBarrelDistortCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	args := strings.Fields(cmd.Message.Content)
	a, _ := strconv.ParseFloat(args[2], 64)
	b, _ := strconv.ParseFloat(args[3], 64)
	c, _ := strconv.ParseFloat(args[4], 64)
	d, _ := strconv.ParseFloat(args[5], 64)

	return applyVisual(&cmd.Command, "ibarrel", func(f *media.VideoFile) (*media.FrameData, error) {
		return runMagick(f, nil, "-distort", "BarrelInverse", fmt.Sprintf("%f %f %f %f", a, b, c, d))
	})
}
