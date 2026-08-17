package image

import (
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/helpers"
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

	results, err := media.Find(cmd.Session, cmd.Message, []media.Request{
		{Kinds: []media.Kind{media.KindImage, media.KindGif, media.KindVideo}, Count: 1},
	}, media.DefaultHistoryLimit)
	if err != nil {
		return err
	}
	cand := results[0][0]

	inFile, inCleanup, err := media.Download(cand)
	if err != nil {
		return err
	}
	defer inCleanup()

	outFile, outCleanup, err := media.MakeTempOutput(cand.Kind, cand.Filename)
	if err != nil {
		return err
	}
	defer outCleanup()

	var command *exec.Cmd
	switch cand.Kind {
	case media.KindVideo:
		// H.264 (the default codec for .mp4/.mov/.m4v containers) requires even
		// dimensions, so for those round the requested size up to the next even
		// number; the extra row/column reads as a little more black pad. Other
		// containers/codecs accept odd sizes, so leave their dimensions exact.
		vW, vH := width, height
		switch strings.ToLower(filepath.Ext(outFile)) {
		case ".mp4", ".mov", ".m4v":
			vW, vH = width+width%2, height+height%2
		}
		// Crop from the top-left to at most the source size, then pad out to the
		// requested size so oversized crops are filled with black (video frames
		// cannot be transparent). Commas inside min() are escaped so ffmpeg does
		// not read them as filter separators.
		filter := fmt.Sprintf(
			"crop=min(iw\\,%d):min(ih\\,%d):0:0,pad=%d:%d:0:0:black",
			vW, vH, vW, vH,
		)
		command = exec.Command(
			"ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
			"-i", inFile,
			"-vf", filter,
			"-c:a", "copy",
			outFile,
		)
	default:
		// Images and gifs. -extent anchored at NorthWest crops from the top-left
		// and pads with the background when the requested size is larger than the
		// source. Formats with an alpha channel get transparent fill; the rest
		// (jpeg, bmp) fall back to black.
		bg := "none"
		switch strings.ToLower(filepath.Ext(inFile)) {
		case ".jpg", ".jpeg", ".bmp":
			bg = "black"
		}
		magickArgs := []string{inFile}
		if cand.Kind == media.KindGif {
			magickArgs = append(magickArgs, "-coalesce")
		}
		magickArgs = append(magickArgs,
			"-gravity", "NorthWest",
			"-background", bg,
			"-extent", fmt.Sprintf("%dx%d", width, height),
			outFile,
		)
		command = exec.Command("magick", magickArgs...)
	}

	fmt.Println("Running command:", strings.Join(command.Args, " "))
	if out, err := command.CombinedOutput(); err != nil {
		return fmt.Errorf("failed to crop media: %w\nOutput: %s", err, string(out))
	}

	if err = helpers.UploadImage(cmd.Session, cmd.Message.ChannelID, outFile); err != nil {
		return fmt.Errorf("error uploading result: %w", err)
	}

	return nil
}
