// stable-audio-with-config.go
package audio

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	modelexec "slugbot/internal/exec"
	"slugbot/internal/io/slog"

	"github.com/BurntSushi/toml"
)

func normalizeTOML(s string) string {
	return unicodeQuoteReplacer.Replace(s)
}

var unicodeQuoteReplacer = strings.NewReplacer(
	// curved quotes
	"\u201C", `"`, "\u201D", `"`,
	"\u2018", `'`, "\u2019", `'`,
	// angle
	"\u00AB", `"`, "\u00BB", `"`,
	"\u2039", `'`, "\u203A", `'`,
	// low-9 / other
	"\u201A", `"`, "\u201E", `"`, "\u201B", `'`,
	// fullwidth
	"\uFF02", `"`, "\uFF07", `'`,
	// fancy primes
	"\u2032", `"`, "\u2033", `"`,
	// BOM / zero-width
	"\uFEFF", "", "\u200B", "",
	// NBSP → space
	"\u00A0", " ",
)

type StableAudioWithConfigCommand struct {
	commands.Command
	traits.Promptable
}

type StableAudioWithConfigParams struct {
	Prompts         map[string]float64 `toml:"prompts"`
	NegativePrompts map[string]float64 `toml:"neg_prompts"`
}

func (c *StableAudioWithConfigCommand) makeFilename(params *StableAudioWithConfigParams, timestamp int64) string {
	combinedStr := ""
	for prompt, weight := range params.Prompts {
		combinedStr += fmt.Sprintf("%s %0.2f ", prompt, weight)
	}
	if len(params.Prompts) > 0 && len(params.NegativePrompts) > 0 {
		combinedStr += "-"
	}
	for prompt, weight := range params.NegativePrompts {
		combinedStr += fmt.Sprintf("%s %0.2f", prompt, weight)
	}
	baseString := whitespaceRegex.ReplaceAllString(combinedStr, "-")
	baseString = forwardSlashRegex.ReplaceAllString(baseString, "")

	return fmt.Sprintf("saudio-%s-%d.wav", baseString, timestamp)
}

func (c *StableAudioWithConfigCommand) Usage() string {
	return "Usage: ```saudio\n<toml config>\n```"
}

func (c *StableAudioWithConfigCommand) Validate() error {
	if c.Session == nil || c.Message == nil {
		return errors.New("invalid context")
	}
	content := c.Message.Content
	len_content := len(content)
	if len_content < 13 {
		slog.Warn("StableAudioWithConfig.Validate: got short message")
		return errors.New(c.Usage())
	}
	if content[:9] != "```saudio" {
		err := fmt.Errorf("StableAudioWithConfig.Validate: got invalid message start: %s", content[0:9])
		slog.Warn(err.Error())
		return err
	}
	if content[len_content-3:len_content] != "```" {
		err := fmt.Errorf("StableAudioWithConfig.Validate: got invalid message end: %s", content[len_content-3:len_content])
		slog.Warn(err.Error())
		return err
	}
	content = strings.TrimSpace(content)
	if !strings.HasPrefix(content, "```saudio") || !strings.HasSuffix(content, "```") {
		return errors.New(c.Usage())
	}
	return nil
}

func ParseTOML(content string) (*StableAudioWithConfigParams, error) {
	params := StableAudioWithConfigParams{
		Prompts:         map[string]float64{},
		NegativePrompts: map[string]float64{},
	}
	if _, err := toml.Decode(content, &params); err != nil {
		return nil, err
	}
	return &params, nil
}

func (cmd *StableAudioWithConfigCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return err
	}

	content := cmd.Message.Content[9 : len(cmd.Message.Content)-3]

	content = normalizeTOML(content)
	params, err := ParseTOML(content)
	if err != nil {
		return fmt.Errorf("failed to parse toml: %w", err)
	}

	toml := content

	timestamp := time.Now().Unix()
	outFile := cmd.makeFilename(params, timestamp)

	initMsgString := fmt.Sprintf("Generating audio for file %s...", outFile)
	slog.Info(initMsgString)
	fp, err := cmd.StartProgress(initMsgString)
	if err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	progressFile := fp.FilePath
	slog.Info("Using progressFile: ", fp.FilePath)

	// if an uploaded wav is attached, use it as the input audio
	var initAudioPath string
	for _, att := range cmd.Message.Attachments {
		if strings.HasSuffix(att.Filename, ".wav") {
			initAudioPath, err = downloadAndSave(att.URL)
			if err != nil {
				slog.Error("failed to download init audio: %v", err)
				return fmt.Errorf("failed to download audio input")
			}

			slog.Trace("Downloaded data into file: ", initAudioPath)
			break
		}
	}

	// if no input audio so far, and the message replies to a message with attached
	// audio, then use that as the input audio
	if initAudioPath == "" && cmd.Message.MessageReference != nil {
		refMsg, err := cmd.Session.ChannelMessage(
			cmd.Message.ChannelID,
			cmd.Message.MessageReference.MessageID,
		)
		if err != nil {
			slog.Warn("could not fetch referenced message: ", err)
		} else {
			for _, att := range refMsg.Attachments {
				if strings.HasSuffix(att.Filename, ".wav") {
					initAudioPath, err = downloadAndSave(att.URL)
					if err != nil {
						slog.Error("failed to download init audio: %v", err)
						return fmt.Errorf("failed to download audio input from reply")
					}
					break
				}
			}
		}
	}

	cmdArgs := []string{
		"--toml",
		"--progress_file", progressFile,
		"--output", outFile,
	}
	if initAudioPath != "" {
		slog.Info("Using input audio file: ", initAudioPath)
		cmdArgs = append(cmdArgs, "--init_audio", initAudioPath)
	} else {
		slog.Info("No input audio detected; proceeding with text only")
	}

	// 4) Invoke sag, piping TOML to stdin
	command := exec.Command("./stable-audio/sag", cmdArgs...)
	command.Stdin = strings.NewReader(toml)
	command.Stdout = os.Stdout
	command.Stderr = os.Stderr

	if err := modelexec.Models.RunTransient(command.Run); err != nil {
		err = fmt.Errorf("error during audio generation: %w", err)
		if stopErr := fp.Stop(); stopErr != nil {
			err = fmt.Errorf("%w; during handling, another error occurred: %w", err, stopErr)
		}
		slog.Error(err.Error())

		return err
	}

	// Send the resulting audio file back to the Discord channel
	return cmd.ReplyFile(outFile, outFile)
}
