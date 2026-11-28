package audio

import (
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"strings"

	"slugbot/internal/io/slog"

	"github.com/bwmarrin/discordgo"
)

var audioExts = []string{".wav", ".mp3", ".flac", ".opus"}

func hasAudioExt(filename string) (string, bool) {
	lower := strings.ToLower(filename)
	for _, ext := range audioExts {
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

// collectTwoAudioURLs returns the two most-recent audio attachment URLs
// reachable from the trigger message, treating sources as an ordered queue:
//  1. attachments of the replied-to message (top-to-bottom), if any
//  2. attachments of recent channel history (newest message first, then
//     that message's attachments top-to-bottom), skipping the trigger and
//     the replied-to message
//
// Returns (urlA, urlB) where urlA is the most recent, urlB the next.
// Used by .scodi and by .saudio3test mix.
func collectTwoAudioURLs(session *discordgo.Session, message *discordgo.MessageCreate) (string, string, error) {
	triggerID := message.ID
	var refID string
	if message.MessageReference != nil {
		refID = message.MessageReference.MessageID
	}

	var queue []string

	if refID != "" {
		ref, err := session.ChannelMessage(message.ChannelID, refID)
		if err != nil {
			return "", "", fmt.Errorf("could not fetch replied-to message: %w", err)
		}
		queue = append(queue, audioURLs(ref.Attachments)...)
		if len(queue) >= 2 {
			return queue[0], queue[1], nil
		}
	}

	msgs, err := session.ChannelMessages(message.ChannelID, 50, message.ID, "", "")
	if err != nil {
		return "", "", fmt.Errorf("could not fetch chat history: %w", err)
	}
	for _, m := range msgs {
		if m.ID == triggerID || (refID != "" && m.ID == refID) {
			continue
		}
		queue = append(queue, audioURLs(m.Attachments)...)
		if len(queue) >= 2 {
			return queue[0], queue[1], nil
		}
	}

	if refID != "" && len(queue) == 0 {
		return "", "", fmt.Errorf("replied-to message has no .wav, .mp3, or .flac attachment")
	}
	if refID != "" {
		return "", "", fmt.Errorf("could not find a second .wav/.mp3/.flac in recent chat history")
	}
	return "", "", fmt.Errorf("need two .wav/.mp3/.flac files in recent chat history (found %d)", len(queue))
}

func downloadAudioFile(rawURL string) (string, error) {
	slog.Trace("Trying to download audio from: ", rawURL)
	resp, err := http.Get(rawURL)
	if err != nil {
		slog.Error("failed to download audio:", err)
		return "", fmt.Errorf("failed to download audio input")
	}
	defer resp.Body.Close()

	tmpf, err := os.CreateTemp("", "audio-input-*"+extFromURL(rawURL))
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
