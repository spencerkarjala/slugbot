package image

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/helpers"
)

type SlideCommand struct {
	commands.Command
}

var validSlideDirections = map[string]bool{
	"right": true, "left": true, "up": true, "down": true,
	"ne": true, "nw": true, "se": true, "sw": true,
}

func (c *SlideCommand) Usage() string {
	return "Usage: `.sim slide [--direction <right|left|up|down|ne|nw|se|sw>] [--frames <N>]`"
}

type slideOpts struct {
	direction string
	frames    string
	framesSet bool
}

func parseSlideArgs(args []string) (slideOpts, error) {
	opts := slideOpts{direction: "right"}
	i := 2
	for i < len(args) {
		switch args[i] {
		case "--direction":
			if i+1 >= len(args) {
				return opts, errors.New("--direction requires a value")
			}
			if !validSlideDirections[args[i+1]] {
				return opts, fmt.Errorf("invalid direction: %s", args[i+1])
			}
			opts.direction = args[i+1]
			i += 2
		case "--frames":
			if i+1 >= len(args) {
				return opts, errors.New("--frames requires a value")
			}
			if _, err := strconv.Atoi(args[i+1]); err != nil {
				return opts, fmt.Errorf("--frames must be an integer: %s", args[i+1])
			}
			opts.frames = args[i+1]
			opts.framesSet = true
			i += 2
		default:
			return opts, fmt.Errorf("unknown argument: %s", args[i])
		}
	}
	return opts, nil
}

func (c *SlideCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || args[1] != "slide" {
		return errors.New(c.Usage())
	}
	if _, err := parseSlideArgs(args); err != nil {
		return errors.New(c.Usage())
	}
	return nil
}

func (cmd *SlideCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	args := strings.Fields(cmd.Message.Content)
	opts, _ := parseSlideArgs(args)

	inFile, _, cleanup, err := helpers.PrepareImageFiles(cmd.Session, cmd.Message)
	if err != nil {
		return err
	}
	defer cleanup()

	gifTmp, err := os.CreateTemp("", "slide-*.gif")
	if err != nil {
		return fmt.Errorf("failed to create gif output: %w", err)
	}
	gifTmp.Close()
	outFile := gifTmp.Name()
	defer os.Remove(outFile)

	bin := filepath.Join("tools", "sim-gpu", "target", "release", "sim-slide")
	binArgs := []string{
		"--input", inFile,
		"--output", outFile,
		"--direction", opts.direction,
	}
	if opts.framesSet {
		binArgs = append(binArgs, "--frames", opts.frames)
	}
	command := exec.Command(bin, binArgs...)
	if out, err := command.CombinedOutput(); err != nil {
		return fmt.Errorf("sim-slide failed: %w\nOutput: %s", err, string(out))
	}

	if err = helpers.UploadImage(cmd.Session, cmd.Message.ChannelID, outFile); err != nil {
		return fmt.Errorf("error uploading image: %w", err)
	}
	return nil
}
