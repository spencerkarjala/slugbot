package media

import (
	"fmt"
	"image"
	"image/draw"
	"image/png"
	"os"
	"path/filepath"
)

// EditRGBFrames applies a file-based RGB editor to each animation or video frame,
// preserving the source transparency. Only the current input and output PNG
// are staged for the editor, which may resize the canvas.
func (v *VideoFile) EditRGBFrames(edit func(input, output string, frame, total int) error) error {
	input := filepath.Join(v.WorkDir, "frame.png")
	output := filepath.Join(v.WorkDir, "edit.png")
	return v.EditRawFrames(func(source *image.NRGBA, frame, total int) (*image.NRGBA, error) {
		if err := writeFramePNG(input, source); err != nil {
			return nil, err
		}
		if err := edit(input, output, frame, total); err != nil {
			return nil, err
		}
		return readFramePNG(output)
	})
}

// EditRawFrames supplies a tightly packed source valid for the callback only.
// Restore source alpha on the edited frame before encoding at its original time.
func (v *VideoFile) EditRawFrames(edit func(*image.NRGBA, int, int) (*image.NRGBA, error)) error {
	if v.Kind != KindGif && v.Kind != KindVideo {
		return fmt.Errorf("expected an animation or video, got %s", v.Kind)
	}
	return v.withRGBAFrames(func(data *FrameData) error {
		readFrame := func(i int) (int, int, []byte, error) {
			width, height, pixels, err := data.rgbaFrame(i)
			if err != nil {
				return 0, 0, nil, err
			}
			source := &image.NRGBA{Pix: pixels, Stride: width * 4, Rect: image.Rect(0, 0, width, height)}
			result, err := edit(source, i+1, len(data.Durations))
			if err != nil {
				return 0, 0, nil, fmt.Errorf("edit frame %d/%d: %w", i+1, len(data.Durations), err)
			}
			w, h := result.Rect.Dx(), result.Rect.Dy()
			if !source.Opaque() {
				for y := range h {
					row := (y * height / h) * source.Stride
					for x := range w {
						result.Pix[y*result.Stride+x*4+3] = source.Pix[row+(x*width/w)*4+3]
					}
				}
			}
			return w, h, result.Pix, nil
		}
		return v.encodeFrames(*data, readFrame)
	})
}

func writeFramePNG(path string, frame *image.NRGBA) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	encoder := png.Encoder{CompressionLevel: png.NoCompression}
	if err := encoder.Encode(f, frame); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func readFramePNG(path string) (*image.NRGBA, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	frame := image.NewNRGBA(b)
	draw.Draw(frame, b, img, b.Min, draw.Src)
	return frame, nil
}
