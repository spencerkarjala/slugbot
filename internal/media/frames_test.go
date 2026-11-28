package media

import (
	"bytes"
	"fmt"
	"io"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestRGBAFramesMemoryAndSpill(t *testing.T) {
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	const size = 3 * 2 * 4
	for _, tc := range []struct{ n, slots int }{{2, 3}, {3, 3}, {4, 3}, {9, 3}, {3, 1}} {
		t.Run(fmt.Sprintf("%d frames in %d slots", tc.n, tc.slots), func(t *testing.T) {
			var input bytes.Buffer
			for i := 0; i < tc.n; i++ {
				fmt.Fprint(&input, "P7\nWIDTH 3\nHEIGHT 2\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n")
				input.Write(bytes.Repeat([]byte{byte(i)}, size))
			}
			s, err := readPAMFrames(&input, int64(tc.slots*size))
			require.NoError(t, err)
			defer s.Close()
			require.Equal(t, tc.n, s.Len())
			require.Equal(t, tc.n > tc.slots, s.spill != nil)
			require.Len(t, s.arena, tc.slots*size)
			for i := tc.n - 1; i >= 0; i-- {
				p, err := s.Frame(i)
				require.NoError(t, err)
				require.Equal(t, bytes.Repeat([]byte{byte(i)}, size), p)
				p[5] = byte(i + 60)
				require.NoError(t, s.Save(i, p))
			}
			for i := 0; i < tc.n; i++ {
				p, err := s.Frame(i)
				require.NoError(t, err)
				require.Equal(t, byte(i+60), p[5])
			}
			if s.spill != nil {
				st, err := s.spill.Stat()
				require.NoError(t, err)
				require.EqualValues(t, (tc.n-tc.slots+1)*size, st.Size())
			}
		})
	}
	_, err := newRGBAFrames(1000, 1000, 100)
	require.Error(t, err)
	_, err = readPAMFrames(bytes.NewBufferString("P7\nWIDTH 3\nHEIGHT 2\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\nx"), 64)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
}

func TestRGBAEncodeVariableFrameTimes(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("FFmpeg required")
	}
	dir := t.TempDir()
	t.Setenv("XDG_CACHE_HOME", dir)
	const w, h = 17, 11
	s, err := newRGBAFrames(w, h, w*h*4)
	require.NoError(t, err)
	defer s.Close()
	for i := 0; i < 3; i++ {
		require.NoError(t, s.appendFrame(bytes.NewReader(bytes.Repeat([]byte{byte(i * 60)}, w*h*4))))
	}
	// The original input supplies the audio stream for the MP4 output.
	source := filepath.Join(dir, "audio.wav")
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.2", source).Run())
	video := VideoFile{Path: source, Kind: KindVideo, WorkDir: dir, Output: filepath.Join(dir, "out.mp4")}
	require.NoError(t, video.Encode(FrameData{Frames: s, Durations: []time.Duration{17 * time.Millisecond, 73 * time.Millisecond, 41 * time.Millisecond}}))
	output, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=duration_time", "-of", "csv=p=0", video.Output).Output()
	require.NoError(t, err)
	require.Equal(t, "0.017000\n0.073000\n0.041000\n", string(output))
}
