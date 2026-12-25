package media

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func TestEditReplyUsesForwardedAttachment(t *testing.T) {
	const signed = "https://cdn.discordapp.com/attachments/1/2/photo.png?ex=abc&hm=a%2Bb+c"
	var msg discordgo.Message
	require.NoError(t, json.Unmarshal([]byte(`{
		"id":"10","channel_id":"42","content":".sedit2 make it glow",
		"attachments":[{"url":"https://example.test/other.png"}],
		"message_reference":{"message_id":"9"},
		"referenced_message":{
			"id":"9","attachments":[],"embeds":[],"components":[],
			"message_reference":{"type":1,"channel_id":"elsewhere","message_id":"original"},
			"message_snapshots":[{"message":{"attachments":[
				{"url":"`+signed+`","filename":"photo.png","content_type":"image/png"}
			]}}]
		}
	}`), &msg))
	// No REST lookup should be needed, even for a different source channel.
	req := Request{Count: 1, Kinds: []Kind{KindImage}}
	got, err := find(nil, &discordgo.MessageCreate{Message: &msg}, []Request{req}, DefaultHistoryLimit, true)
	require.NoError(t, err)
	require.Equal(t, Candidate{URL: signed, Kind: KindImage, Source: SourceAttachment, MIME: "image/png", Filename: "photo.png"}, got[0][0])
}

func TestForwardedMediaFromRESTAndHistory(t *testing.T) {
	const forward = `{"id":"9","message_reference":{"type":1,"channel_id":"elsewhere","message_id":"original"},
		"message_snapshots":[{"message":null},{"message":{
			"content":"https://youtu.be/aB_12345-67",
			"attachments":[{"filename":"clip.wav","url":"https://example.test/clip.wav"}],
			"embeds":[{"type":"gifv","video":{"url":"https://example.test/a.mp4"},"thumbnail":{"url":"https://example.test/poster.jpg"}}]
		}},{"message":{
			"embeds":[{"image":{"url":"https://example.test/b.png"}}],
			"components":[{"type":999},{"type":12,"items":[{"media":{"url":"https://example.test/gallery.mp4"}}]}]
		}}]}`
	for _, mode := range []string{"reply", "history"} {
		t.Run(mode, func(t *testing.T) {
			s, err := discordgo.New("Bot test")
			require.NoError(t, err)
			msg := &discordgo.MessageCreate{Message: &discordgo.Message{ID: "10", ChannelID: "42"}}
			if mode == "reply" {
				msg.MessageReference = &discordgo.MessageReference{MessageID: "9"}
				msg.ReferencedMessage = &discordgo.Message{ID: "9"}
			}
			s.Client.Transport = historyTransport(func(r *http.Request) (*http.Response, error) {
				body := forward
				if mode == "reply" {
					require.Equal(t, discordgo.EndpointChannelMessage("42", "9"), r.URL.String())
				} else {
					require.Equal(t, discordgo.EndpointChannelMessages("42")+"?before=10&limit=50", r.URL.String())
					body = "[" + forward + "]"
				}
				return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(body))}, nil
			})
			got, err := Find(s, msg, []Request{
				{Kinds: []Kind{KindYouTube}, Count: 1},
				{Kinds: []Kind{KindAudio}, Count: 1},
				{Kinds: []Kind{KindImage, KindGif, KindVideo}, Count: 3},
			}, DefaultHistoryLimit)
			require.NoError(t, err)
			require.Equal(t, "aB_12345-67", got[0][0].YouTubeID)
			require.Equal(t, "clip.wav", got[1][0].Filename)
			require.Equal(t, SourceAttachment, got[1][0].Source)
			require.Equal(t, KindGif, got[2][0].Kind)
			require.Equal(t, "https://example.test/a.mp4", got[2][0].URL)
			require.Equal(t, "https://example.test/b.png", got[2][1].URL)
			require.Equal(t, "https://example.test/gallery.mp4", got[2][2].URL)
		})
	}
}

func TestEmptyForwardDoesNotFallBackToHistoryOrOriginal(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.Client.Transport = historyTransport(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, discordgo.EndpointChannelMessage("42", "9"), r.URL.String())
		body := `{"message_reference":{"type":1,"channel_id":"elsewhere","message_id":"original"},
			"message_snapshots":[{"message":{"content":"text only"}}]}`
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(body))}, nil
	})
	msg := &discordgo.MessageCreate{Message: &discordgo.Message{ID: "10", ChannelID: "42",
		MessageReference: &discordgo.MessageReference{MessageID: "9"}}}
	_, err = Find(s, msg, []Request{{Kinds: []Kind{KindImage}, Count: 1}}, DefaultHistoryLimit)
	require.ErrorIs(t, err, ErrNotFound)
}
