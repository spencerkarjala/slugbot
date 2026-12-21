package magik

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func rowPlane(light ...float32) plane {
	f := newPlane(len(light), 1)
	for i, v := range light {
		f.grid[i] = sample{x: float32(i), light: v}
		f.columns[i] = i
	}
	return f
}

func TestTemporalPenalty(t *testing.T) {
	p := newPlanner(4, 1)
	f := rowPlane(0, 1, 10, 100)
	p.solve(&f, 4, 4, 1, 1, nil, nil, 4, 6)
	require.Equal(t, 0, f.path[0])
	// A small improvement in local energy is not worth a one-column jump.
	p.solve(&f, 4, 4, 1, 1, []int{1}, nil, 4, 6)
	require.Equal(t, 1, f.path[0])
	// A large improvement still lets the seam move.
	f.grid[2].light = 100
	p.solve(&f, 4, 4, 1, 1, []int{1}, nil, 4, 6)
	require.Equal(t, 0, f.path[0])
}

func TestSurfaceLooksAheadAndRespectsWindowBoundary(t *testing.T) {
	p := newPlanner(4, 1)
	frames := []plane{rowPlane(10, 10, 10, 100), rowPlane(0, 100, 0, 100)}
	// The first frame has a tie at columns 0 and 1. The next frame favors
	// column 1, so a backward sweep should move the first seam there too.
	p.surface(frames, 4, 4, 1, 1, nil)
	require.Equal(t, 1, frames[0].path[0])
	require.Equal(t, 1, frames[1].path[0])
	p.surface(frames, 4, 4, 1, 1, []int{3})
	require.GreaterOrEqual(t, frames[0].path[0], 2)
	require.InDelta(t, frames[0].path[0], frames[1].path[0], 1)
}

func TestSharedMapUsesWholeClipAndPreservesAlpha(t *testing.T) {
	f := newPlane(2, 1)
	red := []byte{255, 0, 0, 255, 0, 255, 0, 0}
	blue := []byte{0, 0, 255, 0, 0, 0, 255, 255}
	f.load(red, 2, 1, 2, 1, 1)
	f.load(blue, 2, 1, 2, 1, 2)
	require.Equal(t, float32(42.5), f.grid[0].light)
	require.Equal(t, f.grid[0].light, f.grid[1].light)
	// The same midpoint must sample only the current frame's visible color.
	grid := []sample{{x: 0.5}}
	dst := make([]byte, 8)
	render(dst, red, 2, 1, grid, 1, 1)
	require.Equal(t, []byte{255, 0, 0, 128}, dst[:4])
	render(dst, blue, 2, 1, grid, 1, 1)
	require.Equal(t, []byte{0, 0, 255, 128}, dst[:4])
}

func TestCarveThinAndOddCanvases(t *testing.T) {
	for _, size := range [][2]int{{1, 1}, {1, 13}, {11, 2}, {31, 19}} {
		w, h := size[0], size[1]
		for _, scale := range []float64{1, 10} {
			p := newPlanner(w, h)
			frames := []plane{newPlane(w, h), newPlane(w, h)}
			src := make([]byte, w*h*4)
			for i := range src {
				src[i] = byte(i * 71)
			}
			for range 2 {
				for i := range frames {
					frames[i].load(src, w, h, w, h, 1)
				}
				cw, ch := p.carve(frames, w, h, scale, Surface)
				require.Equal(t, frames[0].grid[:cw*ch], frames[1].grid[:cw*ch])
				render(make([]byte, len(src)), src, w, h, frames[0].grid, cw, ch)
			}
		}
	}
}
