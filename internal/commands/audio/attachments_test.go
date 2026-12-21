package audio

import (
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"

	"slugbot/internal/media"
)

func TestAudioInputOrder(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	requests := 0
	s.Client.Transport = stableAudio3InputTransport(func(r *http.Request) (*http.Response, error) {
		requests++
		require.Equal(t, "before=10&limit=50", r.URL.RawQuery)
		page := `[
			{"id":"9","author":{"bot":true},"attachments":[{"filename":"reply.opus","url":"reply.opus"}]},
			{"id":"8","attachments":[{"filename":"ignore.ogg","url":"ignore.ogg"},{"filename":"older.FLAC","url":"older.FLAC"}]}
		]`
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(page))}, nil
	})
	msg := &discordgo.MessageCreate{Message: &discordgo.Message{ID: "10", ChannelID: "channel"}}
	file, err := downloadStableAudio3Input(s, msg)
	require.NoError(t, err)
	require.Empty(t, file)
	require.Zero(t, requests, "a prompt alone must not select old audio")

	msg.MessageReference = &discordgo.MessageReference{MessageID: "9"}
	msg.ReferencedMessage = &discordgo.Message{ID: "9", Attachments: []*discordgo.MessageAttachment{{Filename: "reply.opus", URL: "reply.opus"}}}
	got, err := audioInputs(s, msg, 2, media.DefaultHistoryLimit, audioExts)
	require.NoError(t, err)
	require.Equal(t, "reply.opus", got[0].Filename)
	require.Equal(t, "older.FLAC", got[1].Filename, "must skip a reply already consumed")
	require.Equal(t, 1, requests)

	msg.Attachments = []*discordgo.MessageAttachment{{Filename: "attached.wav", URL: "attached.wav"}}
	got, err = audioInputs(s, msg, 2, media.DefaultHistoryLimit, audioExts)
	require.NoError(t, err)
	require.Equal(t, "attached.wav", got[0].Filename)
	require.Equal(t, "reply.opus", got[1].Filename)
	require.Equal(t, 1, requests)
}
