package media

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

// The encoders use total plays, with zero meaning repeat indefinitely.
func (v *VideoFile) loopCount() (int, error) {
	if v.Kind != KindGif || v.nativeAnimation == "" {
		return 0, nil
	}
	f, err := os.Open(v.Path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	if v.nativeAnimation == "gif" {
		return gifLoops(bufio.NewReader(f))
	}
	var header [12]byte
	if v.nativeAnimation == "webp" {
		if _, err = io.ReadFull(f, header[:]); err != nil {
			return 0, err
		}
	} else {
		if _, err = io.ReadFull(f, header[:8]); err != nil {
			return 0, err
		}
	}
	for {
		if _, err = io.ReadFull(f, header[:8]); err != nil {
			return 0, err
		}
		var skip int64
		if v.nativeAnimation == "webp" {
			size := binary.LittleEndian.Uint32(header[4:8])
			if string(header[:4]) == "ANIM" && size == 6 {
				_, err = io.ReadFull(f, header[:6])
				return int(binary.LittleEndian.Uint16(header[4:6])), err
			}
			skip = int64(size) + int64(size%2)
		} else {
			size := binary.BigEndian.Uint32(header[:4])
			if string(header[4:8]) == "IDAT" {
				return 1, nil
			} // Static PNG with an .apng extension.
			if string(header[4:8]) == "acTL" && size == 8 {
				_, err = io.ReadFull(f, header[:8])
				return int(binary.BigEndian.Uint32(header[4:8])), err
			}
			skip = int64(size) + 4 // PNG checksum
		}
		if _, err = f.Seek(skip, io.SeekCurrent); err != nil {
			return 0, err
		}
	}
}

func gifLoops(r *bufio.Reader) (int, error) {
	var buf [256]byte
	if _, err := io.ReadFull(r, buf[:13]); err != nil {
		return 0, err
	}
	skipPalette := func(flags byte) error {
		if flags&0x80 == 0 {
			return nil
		}
		_, err := r.Discard(3 * (2 << int(flags&7)))
		return err
	}
	if err := skipPalette(buf[10]); err != nil {
		return 0, err
	}
	for {
		tag, err := r.ReadByte()
		if err != nil {
			return 0, err
		}
		app := false
		switch tag {
		case 0x3b:
			return 1, nil
		case 0x2c:
			if _, err = io.ReadFull(r, buf[:9]); err != nil {
				return 0, err
			}
			if err = skipPalette(buf[8]); err != nil {
				return 0, err
			}
			if _, err = r.ReadByte(); err != nil {
				return 0, err
			} // LZW code size
		case 0x21:
			label, err := r.ReadByte()
			if err != nil {
				return 0, err
			}
			app = label == 0xff
		default:
			return 0, fmt.Errorf("unknown GIF block %#x", tag)
		}
		loopExtension := false
		for block := 0; ; block++ {
			n, err := r.ReadByte()
			if err != nil {
				return 0, err
			}
			if n == 0 {
				break
			}
			if _, err = io.ReadFull(r, buf[:n]); err != nil {
				return 0, err
			}
			if app && block == 0 {
				loopExtension = string(buf[:n]) == "NETSCAPE2.0" || string(buf[:n]) == "ANIMEXTS1.0"
			}
			if loopExtension && block == 1 && n == 3 && buf[0] == 1 {
				loops := int(binary.LittleEndian.Uint16(buf[1:3]))
				if loops > 0 {
					loops++
				}
				return loops, nil
			}
		}
	}
}
