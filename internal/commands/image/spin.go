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

type SpinCommand struct {
	commands.Command
}

var validSpinDirections = map[string]bool{
	"cw": true, "ccw": true,
}

func (c *SpinCommand) Usage() string {
	return "Usage: `.sim spin [--direction <cw|ccw>] [--frames <N>]`"
}

type spinOpts struct {
	direction string
	frames    string
	framesSet bool
}

func parseSpinArgs(args []string) (spinOpts, error) {
	opts := spinOpts{direction: "cw"}
	i := 2
	for i < len(args) {
		switch args[i] {
		case "--direction":
			if i+1 >= len(args) {
				return opts, errors.New("--direction requires a value")
			}
			if !validSpinDirections[args[i+1]] {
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

func (c *SpinCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || args[1] != "spin" {
		return errors.New(c.Usage())
	}
	if _, err := parseSpinArgs(args); err != nil {
		return errors.New(c.Usage())
	}
	return nil
}

func (cmd *SpinCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	args := strings.Fields(cmd.Message.Content)
	opts, _ := parseSpinArgs(args)

	inFile, _, cleanup, err := helpers.PrepareImageFiles(cmd.Session, cmd.Message)
	if err != nil {
		return err
	}
	defer cleanup()

	gifTmp, err := os.CreateTemp("", "spin-*.gif")
	if err != nil {
		return fmt.Errorf("failed to create gif output: %w", err)
	}
	gifTmp.Close()
	outFile := gifTmp.Name()
	defer os.Remove(outFile)

	bin := filepath.Join("tools", "sim-gpu", "target", "release", "sim-spin")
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
		return fmt.Errorf("sim-spin failed: %w\nOutput: %s", err, string(out))
	}

	if err = helpers.UploadImage(cmd.Session, cmd.Message.ChannelID, outFile); err != nil {
		return fmt.Errorf("error uploading image: %w", err)
	}
	return nil
}
