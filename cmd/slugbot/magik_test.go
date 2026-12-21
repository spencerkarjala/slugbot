package main

import (
	"bytes"
	"encoding/binary"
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
	"strconv"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"

	"slugbot/internal/commands"
)

func TestMagikCommand(t *testing.T) {
	if _, err := exec.LookPath("magick"); err != nil {
		t.Skip("ImageMagick is required for the magik integration test")
	}
	// Odd, non-square and wider than the 800-pixel working image.
	src := image.NewGray(image.Rect(0, 0, 813, 47))
	for y := 0; y < src.Rect.Dy(); y++ {
		for x := 0; x < src.Rect.Dx(); x++ {
			src.SetGray(x, y, color.Gray{Y: uint8(x*y + x)})
		}
	}
	var input bytes.Buffer
	require.NoError(t, png.Encode(&input, src))
	warp := func(command string) image.Image {
		t.Helper()
		data := runImageCommand(t, command, "input.png", "processed.png", input.Bytes())
		out, err := png.Decode(bytes.NewReader(data))
		require.NoError(t, err)
		require.Equal(t, src.Bounds(), out.Bounds())
		return out
	}
	require.Equal(t, warp(".sim magik"), warp(".sim magik -scale 2.0"))
	require.Equal(t, warp(".sim magik"), warp(".sim magik -tr"))
	require.NotEqual(t, warp(".sim magik -scale 1"), warp(".sim magik -scale 10"))
	warp(".sim magik -scale 4.5")

	// The second GIF frame is a patch. Both output frames need the full canvas.
	palette := color.Palette{color.Black, color.White}
	first := image.NewPaletted(image.Rect(0, 0, 31, 19), palette)
	patch := image.NewPaletted(image.Rect(3, 2, 10, 8), palette)
	for i := range patch.Pix {
		patch.Pix[i] = 1
	}
	input.Reset()
	require.NoError(t, gif.EncodeAll(&input, &gif.GIF{
		Image: []*image.Paletted{first, patch}, Delay: []int{7, 19}, LoopCount: 3,
	}))
	data := runImageCommand(t, ".sim magik", "input.gif", "processed.webp", input.Bytes())
	checkWebP(t, data, 31, 19, 4, []float64{0.07, 0.19})

	t.Run("Discord external WebP thumbnail", func(t *testing.T) {
		const original = "https://gif.fxtwitter.com/tweet_video/example.webp"
		const proxy = "https://images-ext-1.discordapp.net/external/hash/https/gif.fxtwitter.com/tweet_video/example.webp"
		msg := &discordgo.Message{ID: "2", ChannelID: "3", Content: ".sim magik", Author: &discordgo.User{ID: "4"},
			MessageReference: &discordgo.MessageReference{MessageID: "1"},
			ReferencedMessage: &discordgo.Message{ID: "1", Embeds: []*discordgo.MessageEmbed{{
				Type: discordgo.EmbedTypeImage, URL: original,
				Thumbnail: &discordgo.MessageEmbedThumbnail{URL: original, ProxyURL: proxy},
			}}},
		}
		edited, _ := runImageMessage(t, msg, proxy+"?animated=true", "processed.webp", data)
		checkWebP(t, edited, 31, 19, 4, []float64{0.07, 0.19})
	})

	// Both the encoder and the timing-only path use Discord's playback minimum.
	fromGIF := runImageCommand(t, ".sim frametime 1", "input.gif", "processed.webp", input.Bytes())
	checkWebP(t, fromGIF, 31, 19, 4, []float64{0.011, 0.011})
	var retimed []byte
	t.Run("retime existing WebP without external tools", func(t *testing.T) {
		t.Setenv("PATH", t.TempDir())
		retimed = runImageCommand(t, ".sim frametime 1", "processed.webp", "processed.webp", data)
	})
	checkWebP(t, retimed, 31, 19, 4, []float64{0.011, 0.011})
	require.Len(t, retimed, len(data))
	changed := 0
	for i := range data {
		if retimed[i] != data[i] {
			changed++
		}
	}
	require.Equal(t, 2, changed) // Only the low byte of each duration changed.
}

func TestMagikReplyToTenorGIF(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe", "magick"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s is required for the GIFV integration test", tool)
		}
	}
	path := filepath.Join(t.TempDir(), "animation.mp4")
	// Four distinct frames, a fifth of a second each.
	src := exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i",
		"testsrc=size=64x48:rate=5:duration=0.8", "-f", "lavfi", "-i", "sine=frequency=500:duration=0.8", "-c:a", "aac", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", path)
	log, err := src.CombinedOutput()
	require.NoError(t, err, string(log))
	clip, err := os.ReadFile(path)
	require.NoError(t, err)
	// The same bytes uploaded as a video must stay a video, with the original audio.
	edited := filepath.Join(t.TempDir(), "edited.mp4")
	for _, command := range []string{".sim magik", ".sim magik -3d", ".sim magik -tr", ".sim magik -ssm"} {
		video := runImageCommand(t, command, "source.mp4", "processed.mp4", clip)
		require.NoError(t, os.WriteFile(edited, video, 0600))
		probe, err := exec.Command("ffprobe", "-v", "error", "-show_entries", "stream=codec_name,duration", "-of", "csv=p=0", edited).Output()
		require.NoError(t, err)
		require.Contains(t, string(probe), "h264,0.800000")
		require.Contains(t, strings.ToLower(string(probe)), "aac")
	}
	const videoURL = "https://media.tenor.com/example/tenor.mp4?token=a%2Bb+c"
	const posterURL = "https://media.tenor.com/example/preview.gif"
	var poster bytes.Buffer
	require.NoError(t, gif.Encode(&poster, image.NewGray(image.Rect(0, 0, 64, 48)), nil))
	reply := &discordgo.Message{ID: "10", ChannelID: "2", Embeds: []*discordgo.MessageEmbed{{
		Type: discordgo.EmbedTypeGifv, URL: "https://tenor.com/view/example-gif-123",
		Provider:  &discordgo.MessageEmbedProvider{Name: "Tenor"},
		Thumbnail: &discordgo.MessageEmbedThumbnail{URL: "https://media.tenor.com/example/tenor.png"},
		Video:     &discordgo.MessageEmbedVideo{URL: videoURL},
	}}}
	oldClient := http.DefaultClient
	t.Cleanup(func() { http.DefaultClient = oldClient })
	http.DefaultClient = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.URL.String() == posterURL {
			return &http.Response{StatusCode: 200, Body: io.NopCloser(bytes.NewReader(poster.Bytes()))}, nil
		}
		require.Equal(t, videoURL, req.URL.String())
		return &http.Response{StatusCode: 200, Body: io.NopCloser(bytes.NewReader(clip))}, nil
	})}
	for _, tc := range []struct {
		name   string
		inline *discordgo.Message
	}{
		{"included reply", reply},
		{"fetched reply", nil},
		{"incomplete embed", &discordgo.Message{ID: "10", Embeds: []*discordgo.MessageEmbed{{URL: reply.Embeds[0].URL}}}},
		{"single-frame GIF poster", &discordgo.Message{ID: "10", Embeds: []*discordgo.MessageEmbed{{
			Type: discordgo.EmbedTypeGifv, URL: reply.Embeds[0].URL,
			Image: &discordgo.MessageEmbedImage{URL: posterURL}, Video: reply.Embeds[0].Video,
		}}}},
		{"Tenor without provider or type", &discordgo.Message{ID: "10", Embeds: []*discordgo.MessageEmbed{{
			URL: reply.Embeds[0].URL, Image: &discordgo.MessageEmbedImage{URL: posterURL}, Video: reply.Embeds[0].Video,
		}}}},
		{"Tenor thumbnail before video loads", &discordgo.Message{ID: "10", Embeds: []*discordgo.MessageEmbed{{
			URL: reply.Embeds[0].URL, Thumbnail: reply.Embeds[0].Thumbnail,
		}}}},
		{"animated MP4 attachment", &discordgo.Message{ID: "10", Attachments: []*discordgo.MessageAttachment{{
			URL: videoURL, ContentType: "video/mp4", Filename: "clip.mp4", Flags: 1 << 5,
		}}}},
		{"GIF filename serving MP4", &discordgo.Message{ID: "10", Attachments: []*discordgo.MessageAttachment{{
			URL: videoURL, ContentType: "image/gif", Filename: "clip.gif",
		}}}},
		{"attachment presented as GIFV", &discordgo.Message{ID: "10", Embeds: reply.Embeds,
			Attachments: []*discordgo.MessageAttachment{{URL: videoURL, ContentType: "video/mp4", Filename: "clip.mp4"}},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			session, err := discordgo.New("Bot test")
			require.NoError(t, err)
			var animation []byte
			session.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Method == http.MethodGet {
					require.NotSame(t, reply, tc.inline)
					require.Equal(t, "10", filepath.Base(req.URL.Path))
					body, err := json.Marshal(reply)
					require.NoError(t, err)
					return discordResponse(string(body)), nil
				}
				file, header, err := req.FormFile("files[0]")
				require.NoError(t, err)
				defer file.Close()
				require.Equal(t, "processed.webp", header.Filename)
				require.Equal(t, "image/webp", header.Header.Get("Content-Type"))
				animation, err = io.ReadAll(file)
				require.NoError(t, err)
				return discordResponse(`{"id":"reply"}`), nil
			})
			msg := &discordgo.Message{ID: "11", ChannelID: "2", Content: ".sim magik",
				Author: &discordgo.User{ID: "3"}, MessageReference: &discordgo.MessageReference{MessageID: "10"},
				ReferencedMessage: tc.inline}
			require.NoError(t, dispatchCommand(commands.Command{Session: session, Message: &discordgo.MessageCreate{Message: msg}}))
			checkWebP(t, animation, 64, 48, 0, []float64{0.2, 0.2, 0.2, 0.2})
		})
	}
}

// Check the container, canvas, loop count, and each displayed frame's duration.
func checkWebP(t *testing.T, data []byte, width, height, loops int, durations []float64) {
	t.Helper()
	require.GreaterOrEqual(t, len(data), 12)
	require.Equal(t, "WEBP", string(data[8:12]))
	loopOffset := bytes.Index(data, []byte("ANIM"))
	require.GreaterOrEqual(t, loopOffset, 0)
	require.Equal(t, loops, int(binary.LittleEndian.Uint16(data[loopOffset+12:])))
	path := filepath.Join(t.TempDir(), "reply.webp")
	require.NoError(t, os.WriteFile(path, data, 0600))
	frames, err := exec.Command("ffprobe", "-v", "error", "-show_entries", "frame=width,height,duration_time", "-of", "json", path).Output()
	require.NoError(t, err)
	var info struct {
		Frames []struct {
			Width, Height int
			Duration      string `json:"duration_time"`
		}
	}
	require.NoError(t, json.Unmarshal(frames, &info))
	require.Len(t, info.Frames, len(durations))
	for i, frame := range info.Frames {
		require.Equal(t, width, frame.Width)
		require.Equal(t, height, frame.Height)
		d, err := strconv.ParseFloat(frame.Duration, 64)
		require.NoError(t, err)
		require.InDelta(t, durations[i], d, 0.000001)
	}
}

func TestTemporalMagikModes(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required for animated magik", tool)
		}
	}
	t.Setenv("SLUGBOT_MAGIK_CUDA_DIR", t.TempDir())
	// Cross a 3D window boundary, with a changing pattern and unequal delays.
	palette := color.Palette{color.Black, color.White, color.RGBA{R: 200, A: 255}}
	fixture := gif.GIF{LoopCount: 2}
	var delays []float64
	for i := range 35 {
		frame := image.NewPaletted(image.Rect(0, 0, 39, 27), palette)
		for y := range 27 {
			for x := range 39 {
				frame.SetColorIndex(x, y, uint8(((x+i)/4+(y+i)/6+x*y/17)%3))
			}
		}
		fixture.Image = append(fixture.Image, frame)
		fixture.Delay = append(fixture.Delay, 4+i%3)
		delays = append(delays, float64(4+i%3)/100)
	}
	var input bytes.Buffer
	require.NoError(t, gif.EncodeAll(&input, &fixture))
	run := func(flags string) []byte {
		t.Helper()
		out := runImageCommand(t, ".sim magik "+flags, "input.gif", "processed.webp", input.Bytes())
		checkWebP(t, out, 39, 27, 3, delays)
		return out
	}
	tr, shared, surface := run("-tr"), run("-ssm"), run("-3d")
	require.False(t, bytes.Equal(tr, shared))
	require.False(t, bytes.Equal(tr, surface))
	require.False(t, bytes.Equal(shared, surface))
	require.Equal(t, tr, run("--scale 2 --tr"))
	require.False(t, bytes.Equal(tr, run("-tr -scale 6")))
}

func TestMagikRejectsInvalidOptions(t *testing.T) {
	for _, args := range []string{
		"-scale", "-scale 0.9", "-scale 10.1", "-scale NaN", "-scale Inf", "-size 5", "-scale 2 extra",
		"-tr -ssm", "-3d --tr", "-ssm -3d", "-tr -tr", "-scale 1 -scale 2", "-tr -scale", "-3d 1",
	} {
		command := commandHandlers["magik"]()
		command.SetContext(commands.Command{Session: &discordgo.Session{}, Message: &discordgo.MessageCreate{
			Message: &discordgo.Message{Content: ".sim magik " + args},
		}})
		require.ErrorContains(t, command.Validate(), ".sim magik", args)
	}
}

func TestMagikAnimationWithoutImageMagick(t *testing.T) {
	library, err := filepath.Abs("../../tools/sim-gpu/target/magik-cuda/libsim_magik.so")
	require.NoError(t, err)
	if _, err = os.Stat(library); err != nil {
		t.Skip("direct CUDA library unavailable")
	}
	if exec.Command("nvidia-smi", "-L").Run() != nil {
		t.Skip("CUDA device unavailable")
	}
	ffmpeg, err := exec.LookPath("ffmpeg")
	require.NoError(t, err)

	palette := color.Palette{color.Transparent, color.RGBA{R: 220, A: 255}, color.RGBA{B: 210, A: 255}}
	var fixture gif.GIF
	fixture.LoopCount = 2
	for i := range 3 {
		img := image.NewPaletted(image.Rect(0, 0, 83, 47), palette)
		for y := range 47 {
			for x := range 83 {
				img.SetColorIndex(x, y, uint8((x/9+y/5+i)%3))
			}
		}
		fixture.Image = append(fixture.Image, img)
		fixture.Delay = append(fixture.Delay, 3+i)
	}
	var input bytes.Buffer
	require.NoError(t, gif.EncodeAll(&input, &fixture))
	dir := t.TempDir()
	t.Setenv("SLUGBOT_MAGIK_CUDA_DIR", dir)
	cpu := runImageCommand(t, ".sim magik", "input.gif", "processed.webp", input.Bytes())

	// Only the standalone CUDA library and FFmpeg are visible to the helper.
	require.NoError(t, os.Symlink(library, filepath.Join(dir, "libsim_magik.so")))
	require.NoError(t, os.Symlink(ffmpeg, filepath.Join(dir, "ffmpeg")))
	t.Setenv("PATH", dir)
	got := runImageCommand(t, ".sim magik", "input.gif", "processed.webp", input.Bytes())
	require.Equal(t, cpu, got)
}

// Both commands should select the latest bot upload, even when another
// message on the same Discord history page has an unsupported component.
func TestVideoCommandsShareBotAttachmentLookup(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "magick"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	path := filepath.Join(t.TempDir(), "processed.mp4")
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i",
		"testsrc2=size=64x48:rate=5:duration=1", "-c:v", "libx264", path).Run())
	const link = "https://cdn.discordapp.com/attachments/2/8/processed.mp4?ex=abc&hm=a%2Bb+c&"
	oldClient := http.DefaultClient
	t.Cleanup(func() { http.DefaultClient = oldClient })
	http.DefaultClient = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		require.Equal(t, link, req.URL.String())
		f, err := os.Open(path)
		require.NoError(t, err)
		return &http.Response{StatusCode: http.StatusOK, Body: f}, nil
	})}
	for command, output := range map[string]string{".sim magik": "processed.mp4", ".sim snip 0 0.6": "snip.mp4"} {
		t.Run(command, func(t *testing.T) {
			s, err := discordgo.New("Bot test")
			require.NoError(t, err)
			var uploaded bool
			s.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Method == http.MethodGet {
					require.Equal(t, "before=10&limit=50", req.URL.RawQuery)
					return discordResponse(`[
						{"id":"9","author":{"bot":true},"attachments":[{"filename":"processed.mp4","content_type":"video/mp4","url":"` + link + `"}]},
						{"id":"8","components":[{"type":999}]}
					]`), nil
				}
				file, header, err := req.FormFile("files[0]")
				require.NoError(t, err)
				defer file.Close()
				require.Equal(t, output, header.Filename)
				require.Positive(t, header.Size)
				uploaded = true
				return discordResponse(`{"id":"11"}`), nil
			})
			runCommand(s, &discordgo.Message{ID: "10", ChannelID: "2", Author: &discordgo.User{ID: "1"}, Content: command}, false)
			require.True(t, uploaded)
		})
	}
}
