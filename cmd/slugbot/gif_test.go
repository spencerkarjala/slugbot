package main

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func TestSimGif(t *testing.T) {
	require.False(t, isCommand(".sgif"))
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	t.Run("video reply", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "clip.mp4")
		require.NoError(t, exec.Command("ffmpeg", "-v", "error",
			"-f", "lavfi", "-i", "testsrc=size=64x48:rate=5:duration=0.6",
			"-f", "lavfi", "-i", "anullsrc=d=0.6", path).Run())
		video, err := os.ReadFile(path)
		require.NoError(t, err)
		const url = "https://example.test/clip.mp4?ex=abc&hm=a%2Bb+c"
		msg := &discordgo.Message{
			ID: "3", ChannelID: "2", Author: &discordgo.User{ID: "4"}, Content: ".sim gif",
			MessageReference: &discordgo.MessageReference{MessageID: "1"},
			ReferencedMessage: &discordgo.Message{ID: "1", Author: &discordgo.User{Bot: true},
				Attachments: []*discordgo.MessageAttachment{{URL: url}}},
		}
		out, _ := runImageMessage(t, msg, url, "processed.webp", video)
		checkWebP(t, out, 64, 48, 0, []float64{0.2, 0.2, 0.2})
	})
	for _, name := range []string{"opaque", "transparent"} {
		t.Run(name, func(t *testing.T) {
			src := image.NewNRGBA(image.Rect(0, 0, 9, 5))
			for i := range src.Pix {
				src.Pix[i] = 255
			}
			if name == "transparent" {
				src.SetNRGBA(0, 0, color.NRGBA{A: 75})
			}
			var input bytes.Buffer
			require.NoError(t, png.Encode(&input, src))
			out := runImageCommand(t, ".sim gif", "still.png", "processed.webp", input.Bytes())
			checkWebP(t, out, 9, 5, 0, []float64{0.05})
			// The next command must see an animation even with just one frame.
			retimed := runImageCommand(t, ".sim frametime 125", "processed.webp", "processed.webp", out)
			checkWebP(t, retimed, 9, 5, 0, []float64{0.125})
			decode := exec.Command("ffmpeg", "-v", "error", "-i", "pipe:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "-")
			decode.Stdin = bytes.NewReader(out)
			pixels, err := decode.Output()
			require.NoError(t, err)
			require.Equal(t, len(src.Pix), len(pixels))
			require.Equal(t, src.Pix[3], pixels[3])
		})
	}
}
