package main

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"

	"slugbot/internal/commands"
)

func TestResizeImageCommand(t *testing.T) {
	require.False(t, isCommand(".sresize 2"))
	if _, err := exec.LookPath("magick"); err != nil {
		t.Skip("ImageMagick is required for the resize integration test")
	}
	// A black-to-white edge makes the kernel observable in the uploaded pixels.
	src := image.NewGray(image.Rect(0, 0, 5, 9))
	for y := 0; y < 9; y++ {
		for x := 2; x < 5; x++ {
			src.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	var input bytes.Buffer
	require.NoError(t, png.Encode(&input, src))
	for _, tc := range []struct {
		command string
		size    image.Point
		edge    int // expected gray at (3, 0) for a 2x upscale
	}{
		{".sim resize 512x512", image.Pt(512, 512), 0},
		{".sim resize 2", image.Pt(10, 18), 52},
		{".sim resize 0.25", image.Pt(2, 3), 0},
		{".sim resize 0.01", image.Pt(1, 1), 0},
		{".sim resize 10x18 -kernel nearest", image.Pt(10, 18), 0},
		{".sim resize 2 -kernel bilinear", image.Pt(10, 18), 64},
		{".sim resize 2 --kernel bicubic", image.Pt(10, 18), 52},
		{".sim resize 7x3 -kernel lanczos", image.Pt(7, 3), 0},
	} {
		t.Run(tc.command, func(t *testing.T) {
			result := runImageCommand(t, tc.command, "source.png", "processed.png", input.Bytes())
			uploaded, err := png.Decode(bytes.NewReader(result))
			require.NoError(t, err)
			require.Equal(t, tc.size, uploaded.Bounds().Size())
			if tc.size == image.Pt(10, 18) {
				gray := color.GrayModel.Convert(uploaded.At(3, 0)).(color.Gray)
				require.InDelta(t, tc.edge, int(gray.Y), 1)
			}
		})
	}
}

func TestResizeTransparentAnimation(t *testing.T) {
	for _, tool := range []string{"magick", "ffmpeg"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s is required for the animated resize integration test", tool)
		}
	}
	// The square moves between frames. Its old position must become transparent.
	palette := color.Palette{color.Transparent, color.White}
	var src gif.GIF
	for i := 0; i < 2; i++ {
		frame := image.NewPaletted(image.Rect(0, 0, 12, 8), palette)
		for y := 2; y < 6; y++ {
			for x := 1 + 6*i; x < 5+6*i; x++ {
				frame.SetColorIndex(x, y, 1)
			}
		}
		src.Image = append(src.Image, frame)
		src.Delay = append(src.Delay, 10)
		src.Disposal = append(src.Disposal, gif.DisposalBackground)
	}
	var input bytes.Buffer
	require.NoError(t, gif.EncodeAll(&input, &src))
	webp := runImageCommand(t, ".sim resize 2 -kernel nearest", "moving.gif", "processed.webp", input.Bytes())
	path := filepath.Join(t.TempDir(), "moving.webp")
	require.NoError(t, os.WriteFile(path, webp, 0600))
	rgba, err := exec.Command("ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough", "-pix_fmt", "rgba", "-f", "rawvideo", "-").Output()
	require.NoError(t, err)
	const stride = 24 * 16 * 4
	require.Len(t, rgba, 2*stride)
	left, right := (6*24+4)*4+3, (6*24+16)*4+3
	require.Equal(t, []byte{255, 0, 0, 255}, []byte{rgba[left], rgba[right], rgba[stride+left], rgba[stride+right]})
}

// Run the normal Discord dispatch and upload with in-memory HTTP transports.
func runImageCommand(t *testing.T, command, filename, outputName string, input []byte) []byte {
	t.Helper()
	data, _ := runImageCommandReply(t, command, filename, outputName, input)
	return data
}

func runImageCommandReply(t *testing.T, command, filename, outputName string, input []byte) ([]byte, string) {
	t.Helper()
	url := "https://example.test/" + filename
	msg := &discordgo.Message{ID: "1", ChannelID: "2", Content: command, Author: &discordgo.User{ID: "3"},
		Attachments: []*discordgo.MessageAttachment{{Filename: filename, URL: url}},
	}
	return runImageMessage(t, msg, url, outputName, input)
}

func runImageMessage(t *testing.T, msg *discordgo.Message, url, outputName string, input []byte) ([]byte, string) {
	t.Helper()
	return runVisualInputs(t, msg, outputName, map[string][]byte{url: input})
}

func runVisualInputs(t *testing.T, msg *discordgo.Message, outputName string, inputs map[string][]byte) ([]byte, string) {
	t.Helper()
	require.True(t, isCommand(msg.Content))
	oldClient := http.DefaultClient
	defer func() { http.DefaultClient = oldClient }()
	http.DefaultClient = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		input, ok := inputs[req.URL.String()]
		require.True(t, ok, "unexpected input %s", req.URL)
		return &http.Response{StatusCode: 200, Body: io.NopCloser(bytes.NewReader(input))}, nil
	})}
	session, err := discordgo.New("Bot test")
	require.NoError(t, err)
	var uploaded []byte
	var reply discordgo.MessageSend
	session.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		file, header, err := req.FormFile("files[0]")
		require.NoError(t, err)
		defer file.Close()
		require.NoError(t, json.Unmarshal([]byte(req.FormValue("payload_json")), &reply))
		require.Equal(t, outputName, header.Filename)
		uploaded, err = io.ReadAll(file)
		require.NoError(t, err)
		return discordResponse(`{"id":"reply"}`), nil
	})
	require.NoError(t, dispatchCommand(commands.Command{Session: session, Message: &discordgo.MessageCreate{Message: msg}}))
	require.NotEmpty(t, uploaded)
	return uploaded, reply.Content
}
