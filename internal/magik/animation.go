package magik

import (
	"fmt"

	"slugbot/internal/media"
)

// Bound the seam search independently of the output resolution and clip length.
// At 224², 32 planes need about 51 MiB. The frame store may page to disk.
const (
	gridLimit     = 224
	surfaceWindow = 32
)

// Carve edits the frame store in presentation order. Each call owns its seam
// history, including when frames have to be paged out between windows.
func Carve(s *media.RGBAFrames, scale float64, mode Mode) error {
	if mode != Shared && mode != Regularized && mode != Surface {
		return fmt.Errorf("unknown magik mode %q", mode)
	}
	if !(scale >= 1 && scale <= 10) {
		return fmt.Errorf("invalid magik scale %g", scale)
	}
	width, height := s.Width, s.Height
	side := max(gridLimit, width, height)
	w, h := max(1, (width*gridLimit+side/2)/side), max(1, (height*gridLimit+side/2)/side)
	p := newPlanner(w, h)
	dst := make([]byte, width*height*4)

	if mode == Shared {
		// A temporal mean gives every frame a vote without retaining any RGBA slices.
		frames := []plane{newPlane(w, h)}
		for i := range s.Len() {
			src, err := s.Frame(i)
			if err != nil {
				return err
			}
			frames[0].load(src, width, height, w, h, i+1)
		}
		cw, ch := p.carve(frames, w, h, scale, mode)
		return s.Transform(func(src []byte) error {
			render(dst, src, width, height, frames[0].grid, cw, ch)
			copy(src, dst)
			return nil
		})
	}

	count := 1
	if mode == Surface {
		count = min(s.Len(), surfaceWindow)
	}
	frames := make([]plane, count)
	for i := range frames {
		frames[i] = newPlane(w, h)
	}
	for start := 0; start < s.Len(); start += count {
		window := frames[:min(count, s.Len()-start)]
		for j := range window {
			src, err := s.Frame(start + j)
			if err != nil {
				return err
			}
			window[j].load(src, width, height, w, h, 1)
		}
		cw, ch := p.carve(window, w, h, scale, mode)
		for j := range window {
			src, err := s.Frame(start + j)
			if err != nil {
				return err
			}
			render(dst, src, width, height, window[j].grid, cw, ch)
			if err = s.Save(start+j, dst); err != nil {
				return err
			}
		}
	}
	return nil
}

// Average opacity-weighted brightness over each cell. Store the center of
// each cell in source pixels so the output can sample full-resolution color.
func (f *plane) load(src []byte, width, height, w, h, n int) {
	for y := range h {
		top, bottom := y*height/h, (y+1)*height/h
		for x := range w {
			left, right := x*width/w, (x+1)*width/w
			var sum int64
			for row := top; row < bottom; row++ {
				for i, end := (row*width+left)*4, (row*width+right)*4; i < end; i += 4 {
					sum += (int64(src[i]) + int64(src[i+1]) + int64(src[i+2])) * int64(src[i+3])
				}
			}
			light := float32(sum) / float32((bottom-top)*(right-left)*3*255)
			v := &f.grid[y*w+x]
			v.x, v.y = float32(left+right-1)/2, float32(top+bottom-1)/2
			if n == 1 {
				v.light = light
			} else {
				v.light += (light - v.light) / float32(n)
			}
		}
	}
}

func lerp(a, b, t float32) float32 { return a + (b-a)*t }

// Interpolate the carved coordinate grid, then sample only the current
// frame. Temporal coupling never blends colors from different timestamps.
func render(dst, src []byte, width, height int, grid []sample, w, h int) {
	for y := range height {
		v := max(0, (float32(y)+0.5)*float32(h)/float32(height)-0.5)
		top, bottom := int(v)*w, min(int(v)+1, h-1)*w
		dy := v - float32(int(v))
		for x := range width {
			u := max(0, (float32(x)+0.5)*float32(w)/float32(width)-0.5)
			left, right := int(u), min(int(u)+1, w-1)
			dx := u - float32(left)
			a, b, c, d := grid[top+left], grid[top+right], grid[bottom+left], grid[bottom+right]
			sx := lerp(lerp(a.x, b.x, dx), lerp(c.x, d.x, dx), dy)
			sy := lerp(lerp(a.y, b.y, dx), lerp(c.y, d.y, dx), dy)
			offset := (y*width + x) * 4
			sampleRGBA(dst[offset:offset+4], src, width, height, sx, sy)
		}
	}
}

func sampleRGBA(out, src []byte, w, h int, x, y float32) {
	x0, y0 := int(x), int(y)
	x1, y1 := min(x0+1, w-1), min(y0+1, h-1)
	dx, dy := x-float32(x0), y-float32(y0)
	a, b, c, d := (y0*w+x0)*4, (y0*w+x1)*4, (y1*w+x0)*4, (y1*w+x1)*4
	wa, wb := (1-dx)*(1-dy)*float32(src[a+3]), dx*(1-dy)*float32(src[b+3])
	wc, wd := (1-dx)*dy*float32(src[c+3]), dx*dy*float32(src[d+3])
	alpha := wa + wb + wc + wd
	out[3] = byte(alpha + 0.5)
	if out[3] == 0 {
		clear(out[:3])
		return
	}
	for i := range 3 {
		out[i] = byte((wa*float32(src[a+i])+wb*float32(src[b+i])+wc*float32(src[c+i])+wd*float32(src[d+i]))/alpha + 0.5)
	}
}
