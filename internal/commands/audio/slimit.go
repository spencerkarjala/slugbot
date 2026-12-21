package audio

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/io/slog"
	"slugbot/internal/media"
)

// LimitCommand applies the Python limiter to a WAV and re-uploads it.
type LimitCommand struct {
	commands.Command
}

// Usage shows basic help for .slimit
func (c *LimitCommand) Usage() string {
	return "Usage: `.slimit` (reply to or attach a .wav/.mp3/.flac file)"
}

func (c *LimitCommand) Validate() error {
	if c.Session == nil || c.Message == nil {
		return fmt.Errorf("invalid session or message")
	}
	// no extra args expected
	return nil
}

func (c *LimitCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	inputs, err := audioInputs(c.Session, c.Message, 1, media.DefaultHistoryLimit, audioExts)
	if err != nil {
		return err
	}
	tmpIn, cleanup, err := media.Download(inputs[0])
	if err != nil {
		return fmt.Errorf("download failed: %w", err)
	}
	defer cleanup()

	// Run the limiter.
	py_path := filepath.Join(".conda", "general-dsp", "bin", "python")
	outFile := fmt.Sprintf("slimit-%d.flac", time.Now().Unix())
	cmd := exec.Command(
		py_path, "py/limiter.py",
		"--input", tmpIn,
		"--output", outFile,
	)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("limiter failed: %w", err)
	}
	defer os.Remove(outFile)

	if err := c.ReplyFile(outFile, outFile); err != nil {
		return fmt.Errorf("send failed: %w", err)
	}

	slog.Info("Delivered limited file:", outFile)
	return nil
}
