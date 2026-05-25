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
