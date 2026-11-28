package image

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

type FrametimeCommand struct {
	commands.Command
}

func (c *FrametimeCommand) Usage() string {
	return "`.sim frametime <ms>` sets each frame's duration in milliseconds. Use a positive whole number. Animated WebP uses a minimum of 11 ms.\n" +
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

	return replyWithVisual(&cmd.Command, "change frame timing", func(f *media.VideoFile) (string, error) {
		applied, err := f.SetFrameTime(ms)
		if err != nil || applied == ms {
			return "", err
		}
		return fmt.Sprintf("chromium has a min frametime of %d ms, so %d was changed to %d. otherwise, discord will render it as 100ms", applied, ms, applied), nil
	}, media.KindGif, media.KindVideo)
}
