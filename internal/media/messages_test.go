package media

import (
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

type historyTransport func(*http.Request) (*http.Response, error)

func (f historyTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestVisualPairCountsEachEmbedOnce(t *testing.T) {
	const clip = "https://example.test/clip.mp4"
	const still = "https://example.test/still.png"
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.Client.Transport = historyTransport(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, "before=10&limit=50", r.URL.RawQuery)
		page := `[{"id":"9","attachments":[{"url":"` + clip + `"}]},
			{"id":"8","components":[{"type":17,"components":[{"type":12,"items":[{"media":{"url":"` + still + `"}}]}]}]}]`
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(page))}, nil
	})
	req := Request{Count: 2, Kinds: []Kind{KindImage, KindGif, KindVideo}}
	for _, tc := range []struct {
		typ  discordgo.EmbedType
		want Kind
	}{{discordgo.EmbedTypeGifv, KindGif}, {discordgo.EmbedTypeVideo, KindVideo}} {
		msg := &discordgo.MessageCreate{Message: &discordgo.Message{
			ID: "10", ChannelID: "2", MessageReference: &discordgo.MessageReference{MessageID: "9"},
			ReferencedMessage: &discordgo.Message{ID: "9", Embeds: []*discordgo.MessageEmbed{{
				Type: tc.typ, Video: &discordgo.MessageEmbedVideo{URL: clip},
				Thumbnail: &discordgo.MessageEmbedThumbnail{URL: "https://example.test/poster.jpg"},
			}}},
		}}
		got, err := Find(s, msg, []Request{req}, DefaultHistoryLimit)
		require.NoError(t, err)
		require.Equal(t, tc.want, got[0][0].Kind)
		require.Equal(t, clip, got[0][0].URL)
		require.Equal(t, still, got[0][1].URL)
		_, err = Find(s, msg, []Request{req}, 0)
		require.ErrorIs(t, err, ErrNotFound)
	}
}

func TestBotVideoInHistory(t *testing.T) {
	const video = `{"id":"1584640590187069452","type":19,"author":{"id":"1369080731611172885","bot":true},
		"attachments":[{"filename":"processed.mp4","content_type":"video/mp4","size":1048870,
		"url":"https://cdn.discordapp.com/attachments/1131092332264042570/1584640589763453040/processed.mp4?ex=abc&hm=a%2Bb+c&"}],
		"embeds":[],"components":[]}`
	// A component unsupported by discordgo in an unrelated older message
	// used to make even the first attachment disappear from the result.
	const page = "[" + video + `,{"id":"2","components":[{"type":999}]}]`
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.Client.Transport = historyTransport(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, "before=1584640590187069453&limit=50", r.URL.RawQuery)
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(page))}, nil
	})
	msg := &discordgo.MessageCreate{Message: &discordgo.Message{
		ID: "1584640590187069453", ChannelID: "1131092332264042570", Content: ".sim magik",
	}}
	_, err = s.ChannelMessages(msg.ChannelID, DefaultHistoryLimit, msg.ID, "", "")
	require.ErrorIs(t, err, discordgo.ErrJSONUnmarshal)
	got, err := Find(s, msg, []Request{{Kinds: []Kind{KindImage, KindGif, KindVideo}, Count: 1}}, DefaultHistoryLimit)
	require.NoError(t, err)
	require.Equal(t, KindVideo, got[0][0].Kind)
	require.Equal(t, "processed.mp4", got[0][0].Filename)
	require.True(t, strings.HasSuffix(got[0][0].URL, "?ex=abc&hm=a%2Bb+c&"))
}

func TestHistoryFailureIsNotMissingMedia(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.Client.Transport = historyTransport(func(*http.Request) (*http.Response, error) {
		return nil, errors.New("network unavailable")
	})
	msg := &discordgo.MessageCreate{Message: &discordgo.Message{ID: "10", ChannelID: "2"}}
	_, err = Find(s, msg, []Request{{Kinds: []Kind{KindVideo}, Count: 1}}, DefaultHistoryLimit)
	require.ErrorContains(t, err, "could not read channel history")
	require.NotErrorIs(t, err, ErrNotFound)
}
