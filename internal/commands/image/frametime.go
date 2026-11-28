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
	return "`.sim frametime <ms>` sets the duration of each frame in an animation or video. Use a positive whole number of milliseconds.\n" +
		"`.sim frametime 50` plays at 20 fps."
}

// A zero duration requests help. Edits require a positive duration.
func (c *FrametimeCommand) milliseconds() (int, error) {
	if c.Session == nil {
		return 0, errors.New("invalid session reference")
	}
	if c.Message == nil || c.Message.Message == nil {
		return 0, errors.New("invalid message reference")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || args[1] != "frametime" {
		return 0, errors.New(c.Usage())
	}
	for _, arg := range args[2:] {
		if arg == "-help" || arg == "--help" {
			return 0, nil
		}
	}
	if len(args) != 3 {
		return 0, errors.New(c.Usage())
	}
	ms, err := strconv.Atoi(args[2])
	if err != nil || ms <= 0 {
		return 0, errors.New(c.Usage())
	}
	return ms, nil
}

func (c *FrametimeCommand) Validate() error {
	_, err := c.milliseconds()
	return err
}

func (cmd *FrametimeCommand) Apply() error {
	ms, err := cmd.milliseconds()
	if err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}
	if ms == 0 {
		return cmd.Reply(cmd.Usage())
	}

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
