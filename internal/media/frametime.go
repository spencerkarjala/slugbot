package media

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"time"
)

const maxWebPFrameMS = 1<<24 - 1

// SetFrameTime writes the retimed attachment and returns the applied delay in milliseconds.
func (v *VideoFile) SetFrameTime(ms int) (int, error) {
	if ms <= 0 || int64(ms) > math.MaxInt64/int64(time.Millisecond) {
		return 0, fmt.Errorf("invalid frame duration %d ms", ms)
	}
	if v.Kind == KindGif {
		if ms > maxWebPFrameMS {
			return 0, fmt.Errorf("WebP frames support at most %d ms", maxWebPFrameMS)
		}
		// Chromium displays animated-image delays of 10 ms or less as 100 ms.
		ms = max(ms, 11)
		if v.nativeAnimation == "webp" {
			return ms, retimeWebP(v.Path, v.Output, ms)
		}
	}

	data, err := v.GetData()
	if err != nil {
		return 0, err
	}
	edited := *data
	edited.Durations = make([]time.Duration, len(data.Durations))
	for i := range edited.Durations {
		edited.Durations[i] = time.Duration(ms) * time.Millisecond
	}
	return ms, v.Encode(edited)
}

// Each ANMF chunk stores a 24-bit little-endian delay after its canvas rectangle.
// Keep all other bytes, including frame payloads, flags, metadata and RIFF padding.
func retimeWebP(input, output string, ms int) error {
	data, err := os.ReadFile(input)
	if err != nil {
		return err
	}
	if len(data) < 12 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WEBP" {
		return fmt.Errorf("invalid WebP header")
	}
	end := 8 + int64(binary.LittleEndian.Uint32(data[4:8]))
	if end < 12 || end > int64(len(data)) {
		return fmt.Errorf("invalid WebP container size")
	}
	frames := 0
	for pos := int64(12); pos < end; {
		if end-pos < 8 {
			return fmt.Errorf("truncated WebP chunk header")
		}
		size := int64(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		next := pos + 8 + size + size%2
		if next > end {
			return fmt.Errorf("truncated WebP chunk")
		}
		if string(data[pos:pos+4]) == "ANMF" {
			if size < 16 {
				return fmt.Errorf("truncated WebP frame header")
			}
			data[pos+20], data[pos+21], data[pos+22] = byte(ms), byte(ms>>8), byte(ms>>16)
			frames++
		}
		pos = next
	}
	if frames == 0 {
		return fmt.Errorf("WebP contains no animation frames")
	}
	return os.WriteFile(output, data, 0600)
}
