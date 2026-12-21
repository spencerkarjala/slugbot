package video

import (
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"

	"slugbot/internal/commands"
)

func TestSnipArguments(t *testing.T) {
	cmd := &SnipCommand{}
	cmd.Message = &discordgo.MessageCreate{Message: &discordgo.Message{}}
	const link = "www.youtube.com/watch?v=1xXu9hFwv4M&t=308s"
	for _, args := range []string{"5:08 5:30 " + link, "<" + link + "> 308 330", "00:05:08 00:05:30 " + link} {
		cmd.Message.Content = ".sim snip " + args
		clip, src, err := cmd.parse()
		require.NoError(t, err)
		require.Equal(t, clipRange{308 * time.Second, 330 * time.Second}, clip)
		require.Equal(t, "1xXu9hFwv4M", src.youtubeID)
	}
	for _, args := range []string{"", "1", "2 2", "3 2", "-1 0", "1:60 2:30", "1 2:90:30", "NaN 3",
		"1 2 bad", "1 2 file:///a.mp4", "1 2 3 4", "--help"} {
		cmd.Message.Content = ".sim snip " + args
		require.EqualError(t, cmd.Validate(), "Usage: `.sim snip <start> <end> [url]`", args)
	}
}

func TestVideoAddress(t *testing.T) {
	for _, addr := range []string{"127.0.0.1:80", "[::1]:80", "169.254.169.254:80", "10.0.0.1:443",
		"[::ffff:192.168.0.1]:80", "[fc00::1]:80", "100.64.0.1:443"} {
		require.Error(t, checkVideoAddress("tcp", addr, nil), addr)
	}
	require.NoError(t, checkVideoAddress("tcp", "1.1.1.1:443", nil))
}

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestFindSnipVideo(t *testing.T) {
	const link = "https://cdn.example.org/movie.webm?x=a%2Bb+c"
	msg := &discordgo.Message{ID: "10", ChannelID: "2", Content: ".sim snip 1 2"}
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	cmd := &commands.Command{Session: s, Message: &discordgo.MessageCreate{Message: msg}}
	s.Client.Transport = roundTrip(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, "10", r.URL.Query().Get("before"))
		body := `[{"content":"no video"},{"content":"watch <` + link + `>"},{"content":"https://youtu.be/aB_12345-67"}]`
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(body))}, nil
	})
	src, err := findVideo(cmd, false)
	require.NoError(t, err)
	require.Equal(t, link, src.url)
	src, err = findVideo(cmd, true)
	require.NoError(t, err)
	require.Equal(t, "aB_12345-67", src.youtubeID)

	msg.MessageReference = &discordgo.MessageReference{MessageID: "9"}
	msg.ReferencedMessage = &discordgo.Message{Attachments: []*discordgo.MessageAttachment{{URL: link}}}
	src, err = findVideo(cmd, false)
	require.NoError(t, err)
	require.Equal(t, link, src.url)
	msg.Attachments = []*discordgo.MessageAttachment{{URL: "https://cdn.example.org/attached.mp4"}}
	src, err = findVideo(cmd, false)
	require.NoError(t, err)
	require.Equal(t, msg.Attachments[0].URL, src.url)
}

func TestSnipDirectLink(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	// The clip starts in the blue part, between keyframes.
	dir := t.TempDir()
	input := filepath.Join(dir, "input.mp4")
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i",
		"color=red:s=64x48:r=20:d=1[r];color=blue:s=64x48:r=20:d=2[b];[r][b]concat=n=2:v=1:a=0",
		"-f", "lavfi", "-i", "sine=duration=3", "-c:v", "libx264", "-sc_threshold", "0", "-c:a", "aac", input).Run())
	const link = "https://cdn.example.org/movie.mp4?signature=a%2Bb+c"
	old := videoClient
	t.Cleanup(func() { videoClient = old })
	videoClient = &http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, link, r.URL.String())
		f, err := os.Open(input)
		require.NoError(t, err)
		return &http.Response{StatusCode: 200, Body: f}, nil
	})}
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	output := filepath.Join(dir, "snip.mp4")
	s.Client.Transport = roundTrip(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, "POST", r.Method)
		file, header, err := r.FormFile("files[0]")
		require.NoError(t, err)
		defer file.Close()
		require.Equal(t, "snip.mp4", header.Filename)
		data, err := io.ReadAll(file)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(output, data, 0600))
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"id":"11"}`))}, nil
	})
	cmd := &SnipCommand{}
	cmd.Session = s
	cmd.Message = &discordgo.MessageCreate{Message: &discordgo.Message{
		ID: "10", ChannelID: "2", Content: ".sim snip 0:01.25 2.25 <" + link + ">",
		MessageReference:  &discordgo.MessageReference{MessageID: "9"},
		ReferencedMessage: &discordgo.Message{Content: "https://example.org/other.mp4"},
	}}
	require.NoError(t, cmd.Apply())
	streams, err := exec.Command("ffprobe", "-v", "error", "-show_entries", "stream=codec_name,duration", "-of", "csv=p=0", output).Output()
	require.NoError(t, err)
	require.Equal(t, "h264,1.000000\naac,1.000000\n", string(streams))
	frame, err := exec.Command("ffmpeg", "-v", "error", "-i", output, "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-").Output()
	require.NoError(t, err)
	require.Len(t, frame, 64*48*3)
	require.True(t, frame[0] < 16 && frame[1] < 16 && frame[2] > 240, "expected a blue frame")
	require.ErrorContains(t, prepareMP4(t.Context(), input, output, 1<<20, &clipRange{5 * time.Second, 6 * time.Second}), "outside")
}
