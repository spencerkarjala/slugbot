package image

import (
	"fmt"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/helpers"
	"slugbot/internal/media"
)

type ConcatCommand struct {
	commands.Command
}

func (c *ConcatCommand) Usage() string {
	return "`.sim concat` plays two inputs in sequence. Attachments come first, then the reply, then recent media. " +
		"Each still adds one 50 ms frame. A GIF or two stills produce silent animated WebP. Other pairs produce MP4."
}

func (c *ConcatCommand) Validate() error {
	return validateVisualCommand(&c.Command, "concat", c.Usage())
}

func (c *ConcatCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return err
	}
	if len(strings.Fields(c.Message.Content)) == 3 {
		return c.Reply(c.Usage())
	}
	req := media.Request{Count: 2, Kinds: []media.Kind{media.KindImage, media.KindGif, media.KindVideo}}
	found, err := media.Find(c.Session, c.Message, []media.Request{req}, media.DefaultHistoryLimit)
	if err != nil {
		return fmt.Errorf("concat needs two images, GIFs, or videos: %w", err)
	}
	var inputs [2]*media.VideoFile
	for i, candidate := range found[0] {
		file, cleanup, err := media.OpenVideoFile(candidate)
		if err != nil {
			return fmt.Errorf("open input %d: %w", i+1, err)
		}
		defer cleanup()
		inputs[i] = file
	}
	path, err := media.Concat(inputs[0], inputs[1])
	if err != nil {
		return fmt.Errorf("concat: %w", err)
	}
	return helpers.UploadImage(&c.Command, path, "")
}
