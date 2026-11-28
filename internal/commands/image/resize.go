package image

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

type ResizeCommand struct {
	commands.Command
}

var resizeFilters = map[string]string{
	"nearest":  "Point",
	"bilinear": "Triangle",
	"bicubic":  "Catrom",
	"lanczos":  "Lanczos",
	"box":      "Box",
	"gaussian": "Gaussian",
	"mitchell": "Mitchell",
}

func (c *ResizeCommand) Usage() string {
	return "Usage: `.sim resize <width>x<height> [-kernel name]` or `.sim resize <scale> [-kernel name]`\n" +
		"Scale rounds each dimension up. Kernels (default bicubic): " + strings.Join(slices.Sorted(maps.Keys(resizeFilters)), ", ")
}

type resizeOptions struct {
	geometry string
	filter   string
}

func (c *ResizeCommand) options() (resizeOptions, error) {
	opts := resizeOptions{filter: resizeFilters["bicubic"]}
	if c.Session == nil || c.Message == nil || c.Message.Message == nil {
		return opts, errors.New("invalid session or message")
	}
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || args[0] != ".sim" || args[1] != "resize" {
		return opts, errors.New(c.Usage())
	}
	args = args[2:]
	switch {
	case len(args) == 3 && (args[1] == "-kernel" || args[1] == "--kernel"):
		filter, ok := resizeFilters[strings.ToLower(args[2])]
		if !ok {
			return opts, fmt.Errorf("unknown resize kernel %q\n%s", args[2], c.Usage())
		}
		opts.filter = filter
	case len(args) != 1:
		return opts, errors.New(c.Usage())
	}
	if w, h, exact := strings.Cut(strings.ToLower(args[0]), "x"); exact {
		width, wErr := strconv.Atoi(w)
		height, hErr := strconv.Atoi(h)
		if wErr != nil || hErr != nil || width <= 0 || height <= 0 {
			return opts, fmt.Errorf("width and height must be positive integers\n%s", c.Usage())
		}
		opts.geometry = fmt.Sprintf("%dx%d!", width, height)
	} else {
		scale, err := strconv.ParseFloat(args[0], 64)
		if err != nil || scale <= 0 || math.IsNaN(scale) || math.IsInf(scale, 0) {
			return opts, fmt.Errorf("scale must be a positive, finite number\n%s", c.Usage())
		}
		factor := strconv.FormatFloat(scale, 'g', -1, 64)
		opts.geometry = fmt.Sprintf("%%[fx:ceil(w*%[1]s)]x%%[fx:ceil(h*%[1]s)]!", factor)
	}
	return opts, nil
}

func (c *ResizeCommand) Validate() error {
	_, err := c.options()
	return err
}

func (c *ResizeCommand) Apply() error {
	opts, err := c.options()
	if err != nil {
		return err
	}
	// FX expands the scaled dimensions to text before ImageMagick parses the geometry.
	return applyVisual(&c.Command, "resize", func(f *media.VideoFile) (*media.FrameData, error) {
		return runMagick(f, nil, "-precision", "17", "-filter", opts.filter, "-resize", opts.geometry)
	})
}
