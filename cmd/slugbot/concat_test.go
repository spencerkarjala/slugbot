package main

import (
	"bytes"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func TestSimConcat(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	// Both animations start with red. The two red frames at the join must
	// remain separate, and the source loop counts must not multiply them.
	animation := func(n int) []byte {
		g := gif.GIF{LoopCount: 3}
		for i := range n {
			frame := image.NewPaletted(image.Rect(0, 0, 32, 24), color.Palette{
				color.RGBA{R: 255, A: 255}, color.RGBA{B: 255, A: 255},
			})
			for j := range frame.Pix {
				frame.Pix[j] = byte(i % 2)
			}
			g.Image = append(g.Image, frame)
			g.Delay = append(g.Delay, 4+i)
		}
		var buf bytes.Buffer
		require.NoError(t, gif.EncodeAll(&buf, &g))
		return buf.Bytes()
	}
	video := func(audio bool) []byte {
		path := filepath.Join(t.TempDir(), "clip.mp4")
		args := []string{"-v", "error", "-f", "lavfi", "-i", "color=green:s=32x24:r=5:d=0.4"}
		if audio {
			args = append(args, "-f", "lavfi", "-i", "anullsrc=d=0.25")
		}
		require.NoError(t, exec.Command("ffmpeg", append(args, path)...).Run())
		b, err := os.ReadFile(path)
		require.NoError(t, err)
		return b
	}
	still := func(w, h int, shade byte) []byte {
		img := image.NewGray(image.Rect(0, 0, w, h))
		for i := range img.Pix {
			img.Pix[i] = shade
		}
		var buf bytes.Buffer
		require.NoError(t, png.Encode(&buf, img))
		return buf.Bytes()
	}
	const base = "https://example.test/"
	inputs := map[string][]byte{
		base + "five.gif": animation(5), base + "eight.gif": animation(8),
		base + "white.png": still(16, 12, 255), base + "black.png": still(32, 24, 0),
		base + "sound.mp4": video(true), base + "silent.mp4": video(false),
	}
	for _, tc := range []struct {
		first, second, ext string
		ms                 []int
	}{
		{"five.gif", "eight.gif", "webp", []int{40, 50, 60, 70, 80, 40, 50, 60, 70, 80, 90, 100, 110}},
		{"white.png", "black.png", "webp", []int{50, 50}},
		{"white.png", "five.gif", "webp", []int{50, 40, 50, 60, 70, 80}},
		{"five.gif", "white.png", "webp", []int{40, 50, 60, 70, 80, 50}},
		{"sound.mp4", "five.gif", "webp", []int{200, 200, 40, 50, 60, 70, 80}},
		{"five.gif", "sound.mp4", "webp", []int{40, 50, 60, 70, 80, 200, 200}},
		{"sound.mp4", "white.png", "mp4", []int{200, 200, 50}},
		{"white.png", "sound.mp4", "mp4", []int{50, 200, 200}},
		{"silent.mp4", "sound.mp4", "mp4", []int{200, 200, 200, 200}},
		{"sound.mp4", "sound.mp4", "mp4", []int{200, 200, 200, 200}},
		{"silent.mp4", "silent.mp4", "mp4", []int{200, 200, 200, 200}},
	} {
		t.Run(tc.first+"+"+tc.second, func(t *testing.T) {
			msg := &discordgo.Message{ID: "10", ChannelID: "2", Author: &discordgo.User{ID: "3"}, Content: ".sim concat",
				Attachments: []*discordgo.MessageAttachment{{URL: base + tc.first}, {URL: base + tc.second}},
			}
			if tc.second == "black.png" {
				msg.MessageReference = &discordgo.MessageReference{MessageID: "9"}
				msg.ReferencedMessage = &discordgo.Message{ID: "9", Attachments: msg.Attachments[1:]}
				msg.Attachments = msg.Attachments[:1]
			}
			out, _ := runVisualInputs(t, msg, "processed."+tc.ext, inputs)
			path := filepath.Join(t.TempDir(), "out."+tc.ext)
			require.NoError(t, os.WriteFile(path, out, 0600))
			var seconds []float64
			total := 0
			for _, delay := range tc.ms {
				seconds = append(seconds, float64(delay)/1000)
				total += delay
			}
			if tc.ext == "webp" {
				checkWebP(t, out, 32, 24, 0, seconds)
			} else {
				times, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=duration_time", "-of", "csv=p=0", path).Output()
				require.NoError(t, err)
				fields := strings.Fields(string(times))
				require.Len(t, fields, len(seconds))
				for i, field := range fields {
					d, err := strconv.ParseFloat(field, 64)
					require.NoError(t, err)
					require.InDelta(t, seconds[i], d, 0.000001)
				}
				audio, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration", "-of", "csv=p=0", path).Output()
				require.NoError(t, err)
				if tc.first == "sound.mp4" || tc.second == "sound.mp4" {
					length, err := strconv.ParseFloat(strings.TrimSpace(string(audio)), 64)
					require.NoError(t, err)
					require.InDelta(t, float64(total)/1000, length, 0.001)
				} else {
					require.Empty(t, audio)
				}
			}
			if tc.second == "black.png" {
				pixels, err := exec.Command("ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "-").Output()
				require.NoError(t, err)
				const stride = 32 * 24 * 4
				require.Equal(t, 2*stride, len(pixels))
				require.Zero(t, pixels[3], "transparent padding")
				require.Greater(t, pixels[(12*32+16)*4], byte(240))
				require.Less(t, pixels[stride+(12*32+16)*4], byte(10))
			}
		})
	}
}
