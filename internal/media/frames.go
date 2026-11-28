package media

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"syscall"
)

// RGBAFrames stores tightly packed, straight-alpha frames of a single canvas size.
// Frame returns a borrowed slice. Call Save after editing it, before reading
// another frame. Disk-backed frames share one scratch buffer.
type RGBAFrames struct {
	Width, Height      int
	count, size, slots int
	arena              []byte // Anonymous mapping, physically backed only as frames arrive.
	spill              *os.File
}

const frameMemoryBudget int64 = 4 << 30

func newRGBAFrames(w, h int, budget int64) (*RGBAFrames, error) {
	if w <= 0 || h <= 0 || int64(w) > budget/4/int64(h) {
		return nil, fmt.Errorf("%dx%d RGBA frame exceeds the frame memory budget", w, h)
	}
	if budget > math.MaxInt {
		return nil, fmt.Errorf("frame budget exceeds addressable memory")
	}
	size := w * h * 4
	slots := int(budget) / size
	arena, err := syscall.Mmap(-1, 0, slots*size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
	if err != nil {
		return nil, fmt.Errorf("reserve RGBA frame memory: %w", err)
	}
	return &RGBAFrames{Width: w, Height: h, size: size, slots: slots, arena: arena}, nil
}

func (s *RGBAFrames) Len() int { return s.count }

func (s *RGBAFrames) slot(i int) []byte { return s.arena[i*s.size : (i+1)*s.size : (i+1)*s.size] }

func (s *RGBAFrames) appendFrame(r io.Reader) error {
	if s.count < s.slots {
		if _, err := io.ReadFull(r, s.slot(s.count)); err != nil {
			return err
		}
	} else {
		scratch := s.slot(s.slots - 1)
		if s.spill == nil {
			// Use the disk cache: the system temporary directory may be a RAM disk.
			cache, err := os.UserCacheDir()
			if err != nil {
				return err
			}
			dir := filepath.Join(cache, "slugbot", "frames")
			if err := os.MkdirAll(dir, 0700); err != nil {
				return err
			}
			s.spill, err = os.CreateTemp(dir, "rgba-*")
			if err != nil {
				return err
			}
			// Reuse the last resident slot for paging, including when only one fits.
			// An unlinked spill is also cleaned up if the bot exits mid-command.
			if err := os.Remove(s.spill.Name()); err != nil {
				return err
			}
			if _, err := s.spill.Write(scratch); err != nil {
				return err
			}
		}
		if _, err := io.ReadFull(r, scratch); err != nil {
			return err
		}
		if _, err := s.spill.Write(scratch); err != nil {
			return err
		}
	}
	s.count++
	return nil
}

func (s *RGBAFrames) Frame(i int) ([]byte, error) {
	if i < 0 || i >= s.count {
		return nil, fmt.Errorf("frame index %d out of range", i)
	}
	if s.spill == nil || i < s.slots-1 {
		return s.slot(i), nil
	}
	scratch := s.slot(s.slots - 1)
	_, err := s.spill.ReadAt(scratch, int64(i-s.slots+1)*int64(s.size))
	return scratch, err
}

func (s *RGBAFrames) Save(i int, pixels []byte) error {
	if i < 0 || i >= s.count || len(pixels) != s.size {
		return fmt.Errorf("invalid replacement for frame %d", i)
	}
	if s.spill == nil || i < s.slots-1 {
		copy(s.slot(i), pixels)
		return nil
	}
	_, err := s.spill.WriteAt(pixels, int64(i-s.slots+1)*int64(s.size))
	return err
}

// Transform applies a same-size edit in place, one displayed frame at a time.
func (s *RGBAFrames) Transform(edit func(pixels []byte) error) error {
	for i := 0; i < s.Len(); i++ {
		p, err := s.Frame(i)
		if err != nil {
			return err
		}
		if err = edit(p); err != nil {
			return fmt.Errorf("edit frame %d: %w", i, err)
		}
		if err = s.Save(i, p); err != nil {
			return err
		}
	}
	return nil
}

func (s *RGBAFrames) Close() {
	if s.spill != nil {
		s.spill.Close()
		s.spill = nil
	}
	if s.arena != nil {
		syscall.Munmap(s.arena)
		s.arena = nil
	}
}

// All frame producers write this 8-bit RGBA PAM header followed by packed rows.
func readRGBAFrame(path string) (width, height int, pixels []byte, err error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, 0, nil, err
	}
	header, pixels, ok := bytes.Cut(data, []byte("ENDHDR\n"))
	const format = "P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\n"
	if !ok {
		return 0, 0, nil, fmt.Errorf("missing PAM header in %s", path)
	}
	_, err = fmt.Sscanf(string(header), format, &width, &height)
	if err != nil || width <= 0 || height <= 0 {
		return 0, 0, nil, fmt.Errorf("invalid RGBA input frame %s", path)
	}
	if width > len(pixels)/4/height || len(pixels) != width*height*4 {
		return 0, 0, nil, fmt.Errorf("incorrect RGBA data length in %s", path)
	}
	return width, height, pixels, nil
}

func (data *FrameData) rgbaFrame(i int) (int, int, []byte, error) {
	if data.Frames != nil {
		p, err := data.Frames.Frame(i)
		return data.Frames.Width, data.Frames.Height, p, err
	}
	return readRGBAFrame(filepath.Join(data.Dir, fmt.Sprintf("frame-%08d.pam", i)))
}
