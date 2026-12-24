package media

import (
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func TestImageEditUsesRepliedBotGalleryVideo(t *testing.T) {
	const clip = "https://cdn.discordapp.com/attachments/1/2/youtube-example.0651697b.mp4?ex=abc&hm=a%2Bb+c"
	const reply = `{"id":"123","author":{"bot":true},"attachments":[],"embeds":[],
		"components":[{"type":17,"components":[
			{"type":10,"content":"Download"},{"type":14},
			{"type":12,"items":[{"media":{"url":"` + clip + `"}}]},
			{"type":14},{"type":10,"content":"Title"},{"type":10,"content":"Duration"}
		]}]}`
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.Client.Transport = historyTransport(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, discordgo.EndpointChannelMessage("42", "123"), r.URL.String())
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(reply))}, nil
	})
	previous := linkClient
	t.Cleanup(func() { linkClient = previous })
	linkClient = &http.Client{Transport: historyTransport(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, clip, r.URL.String())
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader("video"))}, nil
	})}
	msg := &discordgo.MessageCreate{Message: &discordgo.Message{
		ChannelID: "42", Content: ".sedit2 rotate the space",
		MessageReference: &discordgo.MessageReference{MessageID: "123"},
	}}
	file, cleanup, err := FindImageEditInput(s, msg)
	require.NoError(t, err)
	defer cleanup()
	require.Equal(t, KindVideo, file.Kind)
	require.Equal(t, ".mp4", filepath.Ext(file.Path))
	require.Equal(t, ".mp4", filepath.Ext(file.Output))
}

func TestImageEditUsesRepliedGIFVOverPosterAndAttachment(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/clip.mp4" {
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	msg := &discordgo.MessageCreate{Message: &discordgo.Message{
		MessageReference: &discordgo.MessageReference{MessageID: "123"},
		Attachments:      []*discordgo.MessageAttachment{{URL: server.URL + "/attached.png"}},
		ReferencedMessage: &discordgo.Message{Embeds: []*discordgo.MessageEmbed{{
			Type:  discordgo.EmbedTypeGifv,
			Image: &discordgo.MessageEmbedImage{URL: server.URL + "/poster.png"},
			Video: &discordgo.MessageEmbedVideo{URL: server.URL + "/clip.mp4"},
		}}},
	}}
	file, cleanup, err := FindImageEditInput(nil, msg)
	require.NoError(t, err)
	defer cleanup()
	require.Equal(t, KindGif, file.Kind)
	require.Equal(t, ".mp4", filepath.Ext(file.Path))
	require.Equal(t, ".webp", filepath.Ext(file.Output))
}
