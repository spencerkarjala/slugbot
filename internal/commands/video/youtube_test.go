package video

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func TestVideoID(t *testing.T) {
	require.Equal(t, "1xXu9hFwv4M", parseVideoID("www.youtube.com/watch?v=1xXu9hFwv4M&t=308s"))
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

func TestPrepareMP4FitsLimit(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	dir := t.TempDir()
	source := filepath.Join(dir, "source.mp4")
	output := filepath.Join(dir, "video.mp4")
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24",
		"-t", "4", "-c:v", "libx264", "-qp", "0", source).Run())
	const limit int64 = 240000
	before, err := os.Stat(source)
	require.NoError(t, err)
	require.Greater(t, before.Size(), limit)
	require.NoError(t, prepareMP4(t.Context(), source, output, limit, nil))
	after, err := os.Stat(output)
	require.NoError(t, err)
	require.LessOrEqual(t, after.Size(), limit)
	frames, err := exec.Command("ffprobe", "-v", "error", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", output).Output()
	require.NoError(t, err)
	require.Equal(t, "96\n", string(frames))
	require.ErrorContains(t, prepareMP4(t.Context(), source, output, 1000, nil), "too long")
}
