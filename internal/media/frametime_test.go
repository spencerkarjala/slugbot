package media

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestRetimeWebPChunkBounds(t *testing.T) {
	dir := t.TempDir()
	v := VideoFile{Kind: KindGif, nativeAnimation: "webp", Path: filepath.Join(dir, "input.webp"), Output: filepath.Join(dir, "out.webp")}
	// Odd-sized metadata with a padding byte before the frame.
	data := []byte("RIFF\x00\x00\x00\x00WEBPXMP \x03\x00\x00\x00abc\x00ANMF\x10\x00\x00\x00")
	data = append(data, make([]byte, 16)...)
	binary.LittleEndian.PutUint32(data[4:], uint32(len(data)-8))
	require.NoError(t, os.WriteFile(v.Path, data, 0600))
	require.NoError(t, v.SetFrameTime(0x123456))
	got, err := os.ReadFile(v.Output)
	require.NoError(t, err)
	want := append([]byte(nil), data...)
	copy(want[len(want)-4:], []byte{0x56, 0x34, 0x12})
	require.Equal(t, want, got)
	require.Error(t, v.SetFrameTime(1<<24))

	// A truncated file and a chunk extending past the declared RIFF boundary.
	require.NoError(t, os.WriteFile(v.Path, data[:len(data)-1], 0600))
	require.Error(t, v.SetFrameTime(1))
	binary.LittleEndian.PutUint32(data[28:], 0xffffffff)
	require.NoError(t, os.WriteFile(v.Path, data, 0600))
	require.Error(t, v.SetFrameTime(1))
}
