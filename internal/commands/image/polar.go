package image

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

type PolarDistortCommand struct {
	commands.Command
}

func (c *PolarDistortCommand) Usage() string {
	return "Usage: `.sim polar <A>`"
}

func (c *PolarDistortCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}

	args := strings.Fields(c.Message.Content)

	if len(args) != 3 {
		return errors.New(c.Usage())
	}

	if args[1] != "polar" {
		return errors.New(c.Usage())
	}

	if _, err := strconv.ParseFloat(args[2], 64); err != nil {
		return errors.New(c.Usage())
	}

	return nil
}

func (cmd *PolarDistortCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	args := strings.Fields(cmd.Message.Content)
	theta, _ := strconv.ParseFloat(args[2], 64)

	return applyVisual(&cmd.Command, "polar", func(f *media.VideoFile) (*media.FrameData, error) {
		return runMagick(f, nil, "-distort", "Polar", fmt.Sprintf("%f", theta))
	})
}
