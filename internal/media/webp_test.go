package media

import (
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
)

// Threaded decoding can silently corrupt specific VP8 frames on affected
// FFmpeg builds. Check the input option even on unaffected builds and CI.
func TestWebPDecodeThreads(t *testing.T) {
	v := VideoFile{Path: "input.webp", nativeAnimation: "webp"}
	args := v.decodeCommand("pipe:1").Args
	input := slices.Index(args, "-i")
	threads := slices.Index(args, "-threads")
	require.Positive(t, threads)
	require.Less(t, threads+1, input)
	require.Equal(t, "1", args[threads+1])
	require.NotContains(t, args[input:], "-threads")

	// An extension alone doesn't identify the downloaded format.
	for _, format := range []string{"", "gif", "apng"} {
		v.nativeAnimation = format
		require.NotContains(t, v.decodeCommand("pipe:1").Args, "-threads")
	}
}
