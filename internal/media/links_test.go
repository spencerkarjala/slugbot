package media

import (
	"io"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func videoID(m *discordgo.Message) string {
	for _, c := range walkMessage(m) {
		if c.Kind == KindYouTube {
			return c.YouTubeID
		}
	}
	return ""
}

func TestVideoID(t *testing.T) {
	require.Equal(t, "1xXu9hFwv4M", VideoLink("www.youtube.com/watch?v=1xXu9hFwv4M&t=308s").YouTubeID)
	const id = "aB_12345-67"
	for _, content := range []string{
		"watch www.youtube.com/watch?v=" + id + "&t=308s",
		"youtu.be/" + id,
		"see [this](https://m.youtube.com/shorts/" + id + "?si=xyz)",
		"https://example.com/ and https://music.youtube.com/watch?v=" + id + ".",
		"||https://youtube.com/live/" + id + "||",
	} {
		require.Equal(t, id, videoID(&discordgo.Message{Content: content}), content)
	}
	require.Equal(t, id, videoID(&discordgo.Message{Embeds: []*discordgo.MessageEmbed{
		{URL: "https://www.youtube.com/watch?v=" + id},
	}}))
	for _, content := range []string{
		"https://youtube.com/playlist?list=" + id,
		"https://youtube.com@other.example/watch?v=" + id,
		"https://notyoutube.com/watch?v=" + id,
		"other.youtube.com/watch?v=" + id,
		"ftp://youtube.com/watch?v=" + id,
		"https://youtu.be/" + id + "9",
		"https://youtu.be/not-a-video/path",
	} {
		require.Empty(t, videoID(&discordgo.Message{Content: content}), content)
	}
}

func TestDirectLinkDownload(t *testing.T) {
	const link = "https://cdn.example.org/movie.mp4?signature=a%2Bb+c"
	previous := linkClient
	t.Cleanup(func() { linkClient = previous })
	linkClient = &http.Client{Transport: historyTransport(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, link, r.URL.String())
		return &http.Response{StatusCode: http.StatusOK, ContentLength: -1, Body: io.NopCloser(strings.NewReader("video"))}, nil
	})}
	msg := &discordgo.MessageCreate{Message: &discordgo.Message{
		Content:     ".sim snip 1 2 <" + link + ">",
		Attachments: []*discordgo.MessageAttachment{{URL: "https://example.org/other.mp4"}},
	}}
	got, err := Find(nil, msg, []Request{{Kinds: []Kind{KindVideo, KindVideoLink}, Count: 1}}, DefaultHistoryLimit)
	require.NoError(t, err)
	c := got[0][0]
	require.Equal(t, KindVideoLink, c.Kind)
	path, cleanup, err := DownloadContext(t.Context(), c, 5)
	require.NoError(t, err)
	defer cleanup()
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, "video", string(data))
	_, _, err = DownloadContext(t.Context(), c, 4)
	require.ErrorContains(t, err, "download limit")
}

func TestYouTubePlayerDoesNotMaskUploadedVideo(t *testing.T) {
	player := &discordgo.MessageEmbed{Video: &discordgo.MessageEmbedVideo{URL: "https://www.youtube.com/embed/aB_12345-67"}}
	candidates := walkMessage(&discordgo.Message{Embeds: []*discordgo.MessageEmbed{player}})
	require.Len(t, candidates, 1)
	require.Equal(t, KindYouTube, candidates[0].Kind)
}
