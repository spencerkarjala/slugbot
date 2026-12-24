package image

import (
	"errors"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

type GifCommand struct {
	commands.Command
}

func (c *GifCommand) Usage() string {
	return "Use `.sim gif` on a video or image to make a silent, animated WebP. Still images get one frame."
}

func (c *GifCommand) Validate() error {
	return validateVisualCommand(&c.Command, "gif", c.Usage())
}

func validateVisualCommand(c *commands.Command, name, usage string) error {
	if c.Session == nil || c.Message == nil || c.Message.Message == nil {
		return errors.New("invalid session or message")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || args[0] != ".sim" || args[1] != name || len(args) > 3 {
		return errors.New(usage)
	}
	if len(args) == 3 && args[2] != "-h" && args[2] != "-help" && args[2] != "--help" && args[2] != "--usage" {
		return errors.New(usage)
	}
	return nil
}

func (c *GifCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return err
	}
	if len(strings.Fields(c.Message.Content)) == 3 {
		return c.Reply(c.Usage())
	}
	return replyWithVisual(&c.Command, "convert", func(file *media.VideoFile) (string, error) {
		return "", file.ConvertToGIF()
	})
}
