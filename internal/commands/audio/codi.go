package audio

import (
	"fmt"
	"os"
	"os/exec"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	modelexec "slugbot/internal/exec"
	"slugbot/internal/io/slog"
)

type CodiCommand struct {
	commands.Command
	traits.Promptable
}

func (c *CodiCommand) Usage() string {
	return "Usage: `.scodi` (reply to a .wav/.mp3/.flac, or have two of them in recent history)"
}

func (c *CodiCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}
	return nil
}

func (c *CodiCommand) collectWavURLs() (string, string, error) {
	return collectTwoAudioURLs(c.Session, c.Message)
}

func (cmd *CodiCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	fp, err := cmd.StartProgress("Looking up two audio files in chat…")
	if err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	progressFile := fp.FilePath

	urlA, urlB, err := cmd.collectWavURLs()
	if err != nil {
		return err
	}

	nameA, nameB := filenameFromURL(urlA), filenameFromURL(urlB)
	if updateErr := fp.Update(fmt.Sprintf("Merging `%s` and `%s`…", nameA, nameB)); updateErr != nil {
		slog.Warn("failed to update poll message with filenames: ", updateErr)
	}

	pathA, err := downloadAudioFile(urlA)
	if err != nil {
		return fmt.Errorf("failed to download first audio file: %w", err)
	}
	defer os.Remove(pathA)

	pathB, err := downloadAudioFile(urlB)
	if err != nil {
		return fmt.Errorf("failed to download second audio file: %w", err)
	}
	defer os.Remove(pathB)

	timestamp := time.Now().Unix()
	outFile := fmt.Sprintf("scodi-%d.flac", timestamp)

	cmdArgs := []string{
		"run",
		"manipulate.py",
		"--input_a", pathA,
		"--input_b", pathB,
		"--output", outFile,
		"--progress_file", progressFile,
	}
	command := exec.Command("uv", cmdArgs...)
	command.Stdout = os.Stdout
	command.Stderr = os.Stderr
	command.Dir = "./pyproject/codicodec"

	slog.Info("invoking codi: uv run manipulate.py --input_a ", pathA, " --input_b ", pathB, " --output ", outFile)

	if err := modelexec.Models.RunTransient(command.Run); err != nil {
		err = fmt.Errorf("error during codi generation: %w", err)
		if stopErr := fp.Stop(); stopErr != nil {
			err = fmt.Errorf("%w; during handling, another error occurred: %w", err, stopErr)
		}
		slog.Error(err.Error())

		return err
	}

	outPath := "./pyproject/codicodec/" + outFile
	defer os.Remove(outPath)
	return cmd.ReplyFile(outPath, outFile)
}
