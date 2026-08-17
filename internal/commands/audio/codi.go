package audio

import (
	"fmt"
	"os"
	"os/exec"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	"slugbot/internal/discord"
	"slugbot/internal/io/slog"

	"github.com/bwmarrin/discordgo"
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

	triggeringMessage := &discordgo.MessageReference{
		MessageID: cmd.Message.ID,
		ChannelID: cmd.Message.ChannelID,
	}

	fp, err := discord.NewFilePollMessage(
		discord.ConcreteSession{Session: cmd.Session},
		cmd.Message.ChannelID,
		triggeringMessage.MessageID,
		1*time.Second,
	)
	if err != nil {
		return fmt.Errorf("failed to init progress poller: %w", err)
	}

	if err := fp.Start("Looking up two audio files in chat…"); err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	progressFile := fp.FilePath

	urlA, urlB, err := cmd.collectWavURLs()
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	nameA, nameB := filenameFromURL(urlA), filenameFromURL(urlB)
	if updateErr := fp.Message.Update(fmt.Sprintf("Merging `%s` and `%s`…", nameA, nameB)); updateErr != nil {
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

	if err := command.Run(); err != nil {
		err = fmt.Errorf("error during codi generation: %w", err)
		if stopErr := fp.Stop(); stopErr != nil {
			err = fmt.Errorf("%w; during handling, another error occurred: %w", err, stopErr)
		}
		slog.Error(err.Error())

		errorMessage, createMessageErr := discord.NewMessage(discord.ConcreteSession{Session: cmd.Session}, cmd.Message.ChannelID)
		if createMessageErr != nil {
			err = fmt.Errorf("%w; when creating a new discord message, another error occurred: %w", err, createMessageErr)
			return err
		}
		if sendMessageErr := errorMessage.Create(err.Error()); sendMessageErr != nil {
			err = fmt.Errorf("%w; when sending the error message to discord, another error occurred: %w", err, sendMessageErr)
		}
		return err
	}

	outPath := "./pyproject/codicodec/" + outFile
	file, err := os.Open(outPath)
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, "Failed to open output file: "+err.Error(), triggeringMessage)
		return err
	}
	defer file.Close()
	defer os.Remove(outPath)

	finalMessage := &discordgo.MessageSend{
		Files: []*discordgo.File{{
			Name:   outFile,
			Reader: file,
		}},
		Reference: triggeringMessage,
	}

	if _, err := cmd.Session.ChannelMessageSendComplex(cmd.Message.ChannelID, finalMessage); err != nil {
		cmd.Session.ChannelMessageSend(cmd.Message.ChannelID, "Failed to send file: "+err.Error())
		return err
	}

	return nil
}
