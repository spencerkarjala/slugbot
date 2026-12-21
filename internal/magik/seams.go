// Package magik carves temporally related seams for animations.
package magik

type Mode string

const (
	Regularized Mode = "tr"
	Shared      Mode = "ssm"
	Surface     Mode = "3d"
)

// Carry source coordinates through every cut and insertion. Only brightness
// participates in seam selection. Color always comes from the frame being edited.
type sample struct {
	x, y, light float32
}

type plane struct {
	grid, next []sample
	columns    []int // surviving grid indices, packed to the left in each row
	cut        []bool
	path       []int // current seam in the packed rows
}

func newPlane(w, h int) plane {
	return plane{
		grid:    make([]sample, w*h),
		next:    make([]sample, w*h),
		columns: make([]int, w*h),
		cut:     make([]bool, w*h),
		path:    make([]int, max(w, h)),
	}
}

type planner struct {
	parent    []int
	cost, row []float32
	// One path per axis and removal level from the previous frame or
	// window. Corresponding seams use the same packed coordinate system.
	history []int
}

func newPlanner(w, h int) *planner {
	return &planner{parent: make([]int, w*h), cost: make([]float32, max(w, h)), row: make([]float32, max(w, h))}
}

// Solve a minimum-energy path from top to bottom. Each temporal neighbor
// contributes an L1 displacement penalty and a maximum permitted displacement.
// A neighbor's path is itself spatially feasible, so the band stays connected.
func (p *planner) solve(f *plane, pitch, w, h, step int, before, after []int, radius int, penalty float32) {
	prevLo, prevHi := 0, w-1
	for y := range h {
		lo, hi := 0, w-1
		if before != nil {
			lo, hi = max(lo, before[y]-radius), min(hi, before[y]+radius)
		}
		if after != nil {
			lo, hi = max(lo, after[y]-radius), min(hi, after[y]+radius)
		}
		row := f.columns[y*pitch : y*pitch+w]
		for x := lo; x <= hi; x++ {
			left, right := max(0, x-1), min(w-1, x+1)
			energy := abs(f.grid[row[right]].light - f.grid[row[left]].light)
			if right-left == 2 {
				energy *= 0.5
			}
			if before != nil {
				energy += penalty * abs(float32(x-before[y]))
			}
			if after != nil {
				energy += penalty * abs(float32(x-after[y]))
			}
			if y > 0 {
				best, end := max(prevLo, x-step), min(prevHi, x+step)
				for j := best + 1; j <= end; j++ {
					if p.cost[j] < p.cost[best] {
						best = j
					}
				}
				p.parent[y*pitch+x] = best
				energy += p.cost[best]
			}
			p.row[x] = energy
		}
		p.cost, p.row = p.row, p.cost
		prevLo, prevHi = lo, hi
	}
	best := prevLo
	for x := prevLo + 1; x <= prevHi; x++ {
		if p.cost[x] < p.cost[best] {
			best = x
		}
	}
	for y := h - 1; y >= 0; y-- {
		f.path[y] = best
		if y > 0 {
			best = p.parent[y*pitch+best]
		}
	}
}

func abs(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// One seam surface has a column for every (row, time) pair. Initialize it
// forward, then minimize each time slice again with both neighbors fixed.
// Both sweeps enforce the one-column temporal bound. This approximates
// the joint minimum by coordinate descent.
func (p *planner) surface(frames []plane, pitch, w, h, step int, previous []int) {
	const penalty = 2
	before := previous
	for i := range frames {
		p.solve(&frames[i], pitch, w, h, step, before, nil, 1, penalty)
		before = frames[i].path
	}
	for i := len(frames) - 2; i >= 0; i-- {
		before = previous
		if i > 0 {
			before = frames[i-1].path
		}
		p.solve(&frames[i], pitch, w, h, step, before, frames[i+1].path, 1, penalty)
	}
}

func (p *planner) carve(frames []plane, w, h int, scale float64, mode Mode) (int, int) {
	// Regularization costs six brightness levels per column of displacement.
	// A narrow search band also bounds the work after the first frame.
	const radius, penalty = 4, 6
	offset := 0
	for axis := range 4 {
		grow := axis >= 2
		target, step := max(1, w/2), int(scale/2)
		if grow {
			target, step = w*3/2, int(scale)
		}
		seams := max(w, target) - min(w, target)
		for i := range frames {
			f := &frames[i]
			clear(f.cut[:w*h])
			for j := range w * h {
				f.columns[j] = j
			}
		}
		for level := range seams {
			remaining := w - level
			var previous []int
			if offset < len(p.history) {
				previous = p.history[offset : offset+h]
			}
			if mode == Surface {
				p.surface(frames, w, remaining, h, step, previous)
			} else {
				p.solve(&frames[0], w, remaining, h, step, previous, nil, radius, penalty)
			}
			last := frames[len(frames)-1].path[:h]
			if previous == nil {
				p.history = append(p.history, last...)
			} else {
				copy(previous, last)
			}
			offset += h
			for i := range frames {
				f := &frames[i]
				for y, x := range f.path[:h] {
					row := f.columns[y*w : y*w+remaining]
					f.cut[row[x]] = true
					copy(row[x:], row[x+1:])
				}
			}
		}
		for i := range frames {
			frames[i].transpose(w, h, grow)
		}
		w, h = h, target
	}
	return w, h
}

// Shrink by omitting cut samples. Grow by inserting the midpoint between
// each cut and its left neighbor. Transposing prepares the other axis.
func (f *plane) transpose(w, h int, grow bool) {
	for y := range h {
		out := y
		for x := range w {
			i := y*w + x
			v := f.grid[i]
			if f.cut[i] {
				if !grow {
					continue
				}
				left := f.grid[max(y*w, i-1)]
				f.next[out] = sample{(left.x + v.x) / 2, (left.y + v.y) / 2, (left.light + v.light) / 2}
				out += h
			}
			f.next[out] = v
			out += h
		}
	}
	f.grid, f.next = f.next, f.grid
}
