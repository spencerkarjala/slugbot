package audio

import (
	"errors"
	"path"
	"slices"
	"strings"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/media"
)

var audioExts = []string{".wav", ".mp3", ".flac", ".opus"}

func audioInputs(session *discordgo.Session, message *discordgo.MessageCreate, count, history int, extensions []string) ([]media.Candidate, error) {
	req := media.Request{
		Kinds: []media.Kind{media.KindAudio}, Count: count,
		Accept: func(c media.Candidate) bool {
			return c.Source == media.SourceAttachment && slices.Contains(extensions, strings.ToLower(path.Ext(c.Filename)))
		},
	}
	found, err := media.Find(session, message, []media.Request{req}, history)
	if err != nil {
		return nil, err
	}
	return found[0], nil
}

// Generators use text alone unless the user explicitly supplies audio.
func downloadInitAudio(session *discordgo.Session, message *discordgo.MessageCreate, extensions []string) (string, error) {
	inputs, err := audioInputs(session, message, 1, 0, extensions)
	if errors.Is(err, media.ErrNotFound) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	// The generator owns the temporary file for the duration of the job.
	file, _, err := media.Download(inputs[0])
	return file, err
}

func downloadStableAudio3Input(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	return downloadInitAudio(session, message, audioExts)
}
