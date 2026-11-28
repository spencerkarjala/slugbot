package media

import (
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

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
