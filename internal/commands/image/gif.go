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
	return "Use `.sgif` on a video or image to make a silent, animated WebP. Still images get one frame."
}

func (c *GifCommand) Validate() error {
	if c.Session == nil || c.Message == nil || c.Message.Message == nil {
		return errors.New("invalid session or message")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) == 0 || args[0] != ".sgif" || len(args) > 2 {
		return errors.New(c.Usage())
	}
	if len(args) == 2 && args[1] != "-h" && args[1] != "--help" && args[1] != "--usage" {
		return errors.New(c.Usage())
	}
	return nil
}

func (c *GifCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return err
	}
	if strings.TrimSpace(c.Message.Content) != ".sgif" {
		return c.Reply(c.Usage())
	}
	return replyWithVisual(&c.Command, "convert", func(file *media.VideoFile) (string, error) {
		return "", file.ConvertToGIF()
	})
}
