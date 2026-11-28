package image

import (
	"errors"
	"fmt"
	"path/filepath"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

type CropCommand struct {
	commands.Command
}

func (c *CropCommand) Usage() string {
	return "Usage: `.sim crop <width>x<height>` or `.sim crop <width> <height>`"
}

// parseCropSize parses the crop dimensions from the args following ".sim crop".
// Accepts either a single "<width>x<height>" token or two separate
// "<width> <height>" tokens. Both dimensions must be integers greater than zero.
func parseCropSize(args []string) (width, height int, err error) {
	rest := args[2:]

	var wStr, hStr string
	switch len(rest) {
	case 1:
		parts := strings.FieldsFunc(rest[0], func(r rune) bool { return r == 'x' || r == 'X' })
		if len(parts) != 2 {
			return 0, 0, errors.New("size must be in the form <width>x<height>")
		}
		wStr, hStr = parts[0], parts[1]
	case 2:
		wStr, hStr = rest[0], rest[1]
	default:
		return 0, 0, errors.New("size must be <width>x<height> or <width> <height>")
	}

	width, err = strconv.Atoi(wStr)
	if err != nil {
		return 0, 0, fmt.Errorf("width must be an integer: %s", wStr)
	}
	height, err = strconv.Atoi(hStr)
	if err != nil {
		return 0, 0, fmt.Errorf("height must be an integer: %s", hStr)
	}

	if width <= 0 || height <= 0 {
		return 0, 0, errors.New("width and height must be greater than zero")
	}

	return width, height, nil
}

func (c *CropCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}

	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || args[1] != "crop" {
		return errors.New(c.Usage())
	}

	if _, _, err := parseCropSize(args); err != nil {
		return fmt.Errorf("%s\n%s", err.Error(), c.Usage())
	}

	return nil
}

func (cmd *CropCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	args := strings.Fields(cmd.Message.Content)
	width, height, _ := parseCropSize(args)

	return applyVisual(&cmd.Command, "crop", func(f *media.VideoFile) (*media.FrameData, error) {
		bg := "none"
		switch strings.ToLower(filepath.Ext(f.Path)) {
		case ".jpg", ".jpeg", ".bmp":
			bg = "black"
		}
		if f.Kind == media.KindVideo {
			bg = "black"
			switch strings.ToLower(filepath.Ext(f.Path)) {
			case ".mp4", ".mov", ".m4v":
				width += width % 2
				height += height % 2
			}
		}
		return runMagick(f, nil, "-gravity", "NorthWest", "-background", bg, "-extent", fmt.Sprintf("%dx%d", width, height))
	})
}
