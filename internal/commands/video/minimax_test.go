package video

import (
	"encoding/json"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"

	"slugbot/internal/commands"
	modelexec "slugbot/internal/exec"
)

var _ modelexec.Task = (*MiniMaxCommand)(nil)

func TestMiniMaxArgs(t *testing.T) {
	req, err := parseH3Args([]string{"blue", "sky"})
	require.NoError(t, err)
	require.Equal(t, h3Request{Prompt: "blue sky", Length: 5, Steps: 20, Width: 832, Height: 480, Seed: -1}, req)
	req, err = parseH3Args(strings.Fields("a boat -l 15 --width 768 -S 0 --height 1344 -t 10 floats"))
	require.NoError(t, err)
	require.Equal(t, h3Request{Prompt: "a boat floats", Length: 15, Steps: 10, Width: 768, Height: 1344, Seed: 0}, req)
	for _, s := range []string{"", "--seed 2", "x --seed -2", "x -l 0", "x --length 16", "x --length 1.5",
		"x --height 33", "x --width -32", "x --height 1344 --width 1344", "x --width", "x --steps 0",
		"x --steps 10001", "x --init_image path", "x --output file"} {
		_, err := parseH3Args(strings.Fields(s))
		require.Error(t, err, s)
	}
}

func TestMiniMaxTextOnly(t *testing.T) {
	for _, tool := range []string{"python3", "ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	t.Chdir(t.TempDir())
	bin := filepath.Join(h3Project, ".venv", "bin")
	require.NoError(t, os.MkdirAll(bin, 0755))
	python, err := exec.LookPath("python3")
	require.NoError(t, err)
	require.NoError(t, os.Symlink(python, filepath.Join(bin, "python")))
	const worker = `import json, pathlib, sys, shutil
assert sys.argv[1:] == ["--worker"]
for line in sys.stdin:
    r = json.loads(line)
    assert set(r) == {"prompt", "length", "width", "height", "steps", "seed", "output", "progress_file"}
    assert pathlib.Path(r["progress_file"]).is_file()
    pathlib.Path("request.json").write_text(line)
    shutil.copyfile("fixture.mp4", r["output"])
    print('__SLUGBOT_H3_RESPONSE__{"ok": true}', flush=True)
`
	require.NoError(t, os.WriteFile(filepath.Join(h3Project, "generate.py"), []byte(worker), 0644))
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=24:duration=1",
		"-c:v", "libx264", filepath.Join(h3Project, "fixture.mp4")).Run())
	t.Cleanup(func() { require.NoError(t, modelexec.Models.RunTransient(func() error { return nil })) })

	session, err := discordgo.New("Bot test")
	require.NoError(t, err)
	var events []string
	session.Client.Transport = roundTrip(func(r *http.Request) (*http.Response, error) {
		switch {
		case r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/channels/2/messages/1"):
			return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"id":"1","channel_id":"2"}`))}, nil
		case r.Method == http.MethodDelete:
			require.True(t, strings.HasSuffix(r.URL.Path, "/progress"))
			events = append(events, "cleanup")
		case r.Method == http.MethodPost && strings.HasPrefix(r.Header.Get("Content-Type"), "multipart/"):
			require.NoError(t, r.ParseMultipartForm(1<<20))
			file, header, err := r.FormFile("files[0]")
			require.NoError(t, err)
			defer file.Close()
			require.Regexp(t, "^svideo-paper-boat-[0-9]+[.]mp4$", header.Filename)
			data, err := io.ReadAll(file)
			require.NoError(t, err)
			require.Contains(t, string(data), "ftyp")
			events = append(events, "upload")
		case r.Method == http.MethodPost:
			var msg discordgo.Message
			require.NoError(t, json.NewDecoder(r.Body).Decode(&msg))
			require.Contains(t, msg.Content, "MiniMax H3")
			events = append(events, "progress")
		default:
			t.Fatalf("unexpected request %s %s", r.Method, r.URL)
		}
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"id":"progress"}`))}, nil
	})
	cmd := &MiniMaxCommand{}
	cmd.SetContext(commands.Command{Session: session, Message: &discordgo.MessageCreate{Message: &discordgo.Message{
		ID: "1", ChannelID: "2", Content: ".svideo --length 1 paper boat --seed 42 --width 64 --height 64",
		MessageReference: &discordgo.MessageReference{MessageID: "3"},
		Attachments:      []*discordgo.MessageAttachment{{URL: "https://example.invalid/ignored.png"}},
	}}})
	require.NoError(t, cmd.Apply())
	require.Equal(t, []string{"progress", "upload", "cleanup"}, events)
	data, err := os.ReadFile(filepath.Join(h3Project, "request.json"))
	require.NoError(t, err)
	var req h3Request
	require.NoError(t, json.Unmarshal(data, &req))
	require.Equal(t, "paper boat", req.Prompt)
	require.Equal(t, int64(42), req.Seed)
	require.NoFileExists(t, req.ProgressFile)
}
