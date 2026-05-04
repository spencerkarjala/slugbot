package image

import (
	"errors"
	"fmt"
	"image/gif"
	"os"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/helpers"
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
	delayCs := ms / 10
	if delayCs < 1 {
		delayCs = 1
	}

	inFile, outFile, cleanup, err := helpers.PrepareGifFiles(cmd.Session, cmd.Message)
	if err != nil {
		return err
	}
	defer cleanup()

	inF, err := os.Open(inFile)
	if err != nil {
		return fmt.Errorf("failed to open input: %w", err)
	}
	defer inF.Close()

	g, err := gif.DecodeAll(inF)
	if err != nil {
		return fmt.Errorf("failed to decode gif (input must be a .gif): %w", err)
	}

	for i := range g.Delay {
		g.Delay[i] = delayCs
	}

	outF, err := os.Create(outFile)
	if err != nil {
		return fmt.Errorf("failed to create output: %w", err)
	}
	if err := gif.EncodeAll(outF, g); err != nil {
		outF.Close()
		return fmt.Errorf("failed to encode gif: %w", err)
	}
	outF.Close()

	if err = helpers.UploadImage(cmd.Session, cmd.Message.ChannelID, outFile); err != nil {
		return fmt.Errorf("error uploading image: %w", err)
	}
	return nil
}
