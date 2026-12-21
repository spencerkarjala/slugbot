package main

import (
	"encoding/json"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func TestDownloadVideo(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	dir := t.TempDir()
	source := filepath.Join(dir, "input.mkv")
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=5",
		"-f", "lavfi", "-i", "sine", "-t", "1", "-c:v", "mpeg4", "-c:a", "pcm_s16le", source).Run())
	// Stand in for YouTube. Exercise the real conversion and Discord upload.
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	t.Setenv("FIXTURE", source)
	require.NoError(t, os.WriteFile(filepath.Join(dir, "yt-dlp"), []byte(`#!/bin/sh
set -eu
for last do :; done
test "$last" = "https://www.youtube.com/watch?v=aB_12345-67"
cp "$FIXTURE" source.mkv
echo "$PWD/source.mkv"
`), 0700))

	for _, tc := range []struct {
		name  string
		link  string
		ref   *discordgo.MessageReference
		reply *discordgo.Message
		get   string
		body  string
	}{
		{name: "direct link skips history", link: "https://www.youtube.com/watch?v=aB_12345-67&list=pl"},
		{name: "direct link without scheme", link: "www.youtube.com/watch?v=aB_12345-67&t=308s"},
		{name: "direct link overrides reply", link: "<https://youtu.be/aB_12345-67?si=xyz>",
			ref:   &discordgo.MessageReference{MessageID: "9"},
			reply: &discordgo.Message{Content: "https://youtu.be/older000000"}},
		{name: "newest link in this channel", get: "history", body: `[
			{"content":"https://youtube.com/playlist?list=123"},
			{"content":"watch <https://youtu.be/aB_12345-67?si=xyz>"},
			{"content":"https://www.youtube.com/watch?v=older000000"}
		]`},
		{name: "reply skips history", ref: &discordgo.MessageReference{MessageID: "9"},
			reply: &discordgo.Message{Content: "https://www.youtube.com/watch?list=pl&v=aB_12345-67&t=3"}},
		{name: "fetch omitted reply", ref: &discordgo.MessageReference{MessageID: "9"}, get: "reply",
			body: `{"embeds":[{"video":{"url":"https://www.youtube.com/embed/aB_12345-67"}}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, err := discordgo.New("Bot test")
			require.NoError(t, err)
			var uploaded []byte
			s.Client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
				switch r.Method {
				case http.MethodGet:
					switch tc.get {
					case "history":
						require.Equal(t, "10", r.URL.Query().Get("before"))
						require.Equal(t, "50", r.URL.Query().Get("limit"))
					case "reply":
						require.Equal(t, "9", filepath.Base(r.URL.Path))
					default:
						t.Fatal("unexpected lookup")
					}
					return discordResponse(tc.body), nil
				case http.MethodPost:
					file, header, err := r.FormFile("files[0]")
					require.NoError(t, err)
					defer file.Close()
					require.Equal(t, "aB_12345-67.mp4", header.Filename)
					require.Equal(t, "video/mp4", header.Header.Get("Content-Type"))
					uploaded, err = io.ReadAll(file)
					require.NoError(t, err)
					return discordResponse(`{"id":"11"}`), nil
				default:
					t.Fatalf("unexpected request: %v", r.URL)
					return nil, nil
				}
			})
			content := ".sim download"
			if tc.link != "" {
				content += " " + tc.link
			}
			runCommand(s, &discordgo.Message{ID: "10", ChannelID: "2", Content: content,
				Author: &discordgo.User{ID: "1"}, MessageReference: tc.ref, ReferencedMessage: tc.reply}, false)
			require.NotEmpty(t, uploaded)
			file := filepath.Join(t.TempDir(), "uploaded.mp4")
			require.NoError(t, os.WriteFile(file, uploaded, 0600))
			codecs, err := exec.Command("ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", file).Output()
			require.NoError(t, err)
			require.Equal(t, "h264\naac\n", string(codecs))
		})
	}
}

func TestDownloadInvalidLinkDoesNotLookUpOtherVideos(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	var reply discordgo.Message
	s.Client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, http.MethodPost, r.Method)
		require.NoError(t, json.NewDecoder(r.Body).Decode(&reply))
		return discordResponse(`{"id":"11"}`), nil
	})
	runCommand(s, &discordgo.Message{ID: "10", ChannelID: "2", Content: ".sim download https://example.com/watch?v=aB_12345-67",
		Author: &discordgo.User{ID: "1"}, MessageReference: &discordgo.MessageReference{MessageID: "9"}}, false)
	require.Equal(t, "Usage: `.sim download [url]`", reply.Content)
}

func TestSnipYouTubeSection(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	dir := t.TempDir()
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	// Return an already-cut video shorter than the requested start time.
	// Seeking a second time during upload would leave no frames.
	require.NoError(t, os.WriteFile(filepath.Join(dir, "yt-dlp"), []byte(`#!/bin/sh
set -eu
case " $* " in
  *" --download-sections *308-309 "*) ;;
  *) exit 1 ;;
esac
for last do :; done
test "$last" = "https://www.youtube.com/watch?v=aB_12345-67"
ffmpeg -v error -f lavfi -i color=s=64x48:d=1 -c:v libx264 source.mp4
echo "$PWD/source.mp4"
`), 0700))
	msg := &discordgo.Message{ID: "10", ChannelID: "2", Author: &discordgo.User{ID: "1"},
		Content: ".sim snip 5:08 309 www.youtube.com/watch?v=aB_12345-67&t=10s"}
	runImageMessage(t, msg, "", "snip.mp4", nil)
}

func TestDownloadReplyWithoutVideoDoesNotUseHistory(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	var reply discordgo.Message
	s.Client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method == http.MethodGet {
			require.Equal(t, "9", filepath.Base(r.URL.Path))
			return discordResponse(`{"content":"https://youtube.com.example.org/watch?v=aB_12345-67"}`), nil
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&reply))
		return discordResponse(`{"id":"11"}`), nil
	})
	runCommand(s, &discordgo.Message{ID: "10", ChannelID: "2", Content: ".sim download",
		Author: &discordgo.User{ID: "1"}, MessageReference: &discordgo.MessageReference{MessageID: "9"}}, false)
	require.Contains(t, reply.Content, "message you replied to")
}
