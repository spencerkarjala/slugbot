package audio

import (
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path"
	"strings"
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

var codiAudioExts = []string{".wav", ".mp3", ".flac"}

func hasAudioExt(filename string) (string, bool) {
	lower := strings.ToLower(filename)
	for _, ext := range codiAudioExts {
		if strings.HasSuffix(lower, ext) {
			return ext, true
		}
	}
	return "", false
}

func extFromURL(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil {
		return ".wav"
	}
	if ext, ok := hasAudioExt(u.Path); ok {
		return ext
	}
	return ".wav"
}

func downloadAudioFile(rawURL string) (string, error) {
	slog.Trace("Trying to download audio from: ", rawURL)
	resp, err := http.Get(rawURL)
	if err != nil {
		slog.Error("failed to download audio:", err)
		return "", fmt.Errorf("failed to download audio input")
	}
	defer resp.Body.Close()

	tmpf, err := os.CreateTemp("", "scodi-input-*"+extFromURL(rawURL))
	if err != nil {
		slog.Error("failed to create temp file:", err)
		return "", fmt.Errorf("failed to download audio input")
	}
	defer tmpf.Close()

	slog.Trace("Created temporary file for input: ", tmpf.Name())

	if _, err := io.Copy(tmpf, resp.Body); err != nil {
		slog.Error("failed to save audio:", err)
		return "", fmt.Errorf("failed to download audio input")
	}
	return tmpf.Name(), nil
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

func filenameFromURL(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil {
		return rawURL
	}
	name := path.Base(u.Path)
	if name == "" || name == "." || name == "/" {
		return rawURL
	}
	return name
}

func audioURLs(attachments []*discordgo.MessageAttachment) []string {
	var urls []string
	for _, att := range attachments {
		if _, ok := hasAudioExt(att.Filename); ok {
			urls = append(urls, att.URL)
		}
	}
	return urls
}

func (c *CodiCommand) collectWavURLs() (string, string, error) {
	triggerID := c.Message.ID
	var refID string
	if c.Message.MessageReference != nil {
		refID = c.Message.MessageReference.MessageID
	}

	if refID != "" {
		ref, err := c.Session.ChannelMessage(c.Message.ChannelID, refID)
		if err != nil {
			return "", "", fmt.Errorf("could not fetch replied-to message: %w", err)
		}
		urls := audioURLs(ref.Attachments)
		if len(urls) >= 2 {
			return urls[0], urls[1], nil
		}
		if len(urls) == 0 {
			return "", "", fmt.Errorf("replied-to message has no .wav, .mp3, or .flac attachment")
		}
		msgs, err := c.Session.ChannelMessages(c.Message.ChannelID, 50, "", "", "")
		if err != nil {
			return "", "", fmt.Errorf("could not fetch chat history: %w", err)
		}
		for _, m := range msgs {
			if m.ID == triggerID || m.ID == refID {
				continue
			}
			if more := audioURLs(m.Attachments); len(more) > 0 {
				return urls[0], more[0], nil
			}
		}
		return "", "", fmt.Errorf("could not find a second .wav/.mp3/.flac in recent chat history")
	}

	msgs, err := c.Session.ChannelMessages(c.Message.ChannelID, 50, "", "", "")
	if err != nil {
		return "", "", fmt.Errorf("could not fetch chat history: %w", err)
	}
	var found []string
	for _, m := range msgs {
		if m.ID == triggerID {
			continue
		}
		for _, u := range audioURLs(m.Attachments) {
			found = append(found, u)
			if len(found) == 2 {
				return found[0], found[1], nil
			}
		}
	}
	return "", "", fmt.Errorf("need two .wav/.mp3/.flac files in recent chat history (found %d)", len(found))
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
