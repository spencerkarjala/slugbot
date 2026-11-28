package image

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

type FrametimeCommand struct {
	commands.Command
}

func (c *FrametimeCommand) Usage() string {
	return "Usage: `.sim frametime <ms>`"
}

func (c *FrametimeCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) != 3 || args[1] != "frametime" {
		return errors.New(c.Usage())
	}
	if ms, err := strconv.Atoi(args[2]); err != nil || ms <= 0 {
		return errors.New(c.Usage())
	}
	return nil
}

func (cmd *FrametimeCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	args := strings.Fields(cmd.Message.Content)
	ms, _ := strconv.Atoi(args[2])
	return applyVisual(&cmd.Command, "change frame timing", func(f *media.VideoFile) (*media.FrameData, error) {
		data, err := f.GetData()
		if err != nil {
			return nil, err
		}
		edited := *data
		edited.Durations = make([]time.Duration, len(data.Durations))
		for i := range edited.Durations {
			edited.Durations[i] = time.Duration(ms) * time.Millisecond
		}
		return &edited, nil
	}, media.KindGif, media.KindVideo)
}
