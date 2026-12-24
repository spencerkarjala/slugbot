package image

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"io"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	modelexec "slugbot/internal/exec"
	"slugbot/internal/io/slog"
	"slugbot/internal/media"
)

const fluxWorkerResponsePrefix = "__SLUGBOT_FLUX_RESPONSE__"

type FluxModel int

const (
	FluxSchnell FluxModel = iota
	FluxKlein
)

type fluxWorkerRequest struct {
	Model         FluxModel `json:"-"`
	Fast          bool      `json:"fast,omitempty"`
	FrameSize     *[2]int   `json:"frame_size,omitempty"`
	FrameCache    string    `json:"frame_cache,omitempty"`
	Prompt        string    `json:"prompt"`
	Output        string    `json:"output"`
	ProgressFile  string    `json:"progress_file,omitempty"`
	Width         int       `json:"width,omitempty"`
	Height        int       `json:"height,omitempty"`
	Steps         int       `json:"steps"`
	GuidanceScale float64   `json:"guidance_scale"`
	Seed          int64     `json:"seed"`
	InitImage     string    `json:"init_image,omitempty"`
	Strength      *float64  `json:"strength,omitempty"`
}

func newFluxWorkerRequest(params *FluxParams, output, progress, initImage string) fluxWorkerRequest {
	request := fluxWorkerRequest{
		Model: params.Model, Fast: params.Fast,
		Prompt: params.Prompt, Output: output, ProgressFile: progress,
		Width: params.Width, Height: params.Height, Steps: params.Steps,
		GuidanceScale: params.GuidanceScale, Seed: params.Seed,
		InitImage: initImage,
	}
	// Let the image worker infer omitted edit dimensions from the oriented
	// source image. Explicit overrides, including 512, must still reach it.
	if initImage != "" {
		if !params.WidthSet {
			request.Width = 0
		}
		if !params.HeightSet {
			request.Height = 0
		}
	}
	if params.Model == FluxSchnell {
		strength := params.Strength
		request.Strength = &strength
	}
	return request
}

type fluxWorkerResponse struct {
	OK    bool   `json:"ok"`
	Error string `json:"error"`
}

type fluxWorker struct {
	mu             sync.Mutex
	commandFactory func(FluxModel) *exec.Cmd
	model          FluxModel
	cmd            *exec.Cmd
	stdin          io.WriteCloser
	stdout         *bufio.Reader
}

var persistentFluxWorker = &fluxWorker{commandFactory: func(model FluxModel) *exec.Cmd {
	script := "generate_local.py"
	if model == FluxKlein {
		script = "generate_klein.py"
	}
	// Own the Python process directly so shutdown (including a forced kill)
	// cannot leave a GPU-resident child behind an exited launcher.
	cmd := exec.Command("./.venv/bin/python", script, "--worker")
	cmd.Dir = "./pyproject/flux"
	return cmd
}}

func (w *fluxWorker) startLocked(model FluxModel) error {
	cmd := w.commandFactory(model)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("create FLUX worker stdin: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		stdin.Close()
		return fmt.Errorf("create FLUX worker stdout: %w", err)
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		stdin.Close()
		stdout.Close()
		return fmt.Errorf("start FLUX worker: %w", err)
	}
	w.cmd, w.stdin, w.stdout = cmd, stdin, bufio.NewReader(stdout)
	w.model = model
	return nil
}

func (w *fluxWorker) stopLocked() error {
	if w.cmd == nil {
		return nil
	}
	err := modelexec.StopModelWorker(w.cmd, w.stdin)
	w.cmd, w.stdin, w.stdout = nil, nil, nil
	if err != nil {
		return fmt.Errorf("stop FLUX worker: %w", err)
	}
	return nil
}

func (w *fluxWorker) failLocked(err error) error {
	return errors.Join(err, w.stopLocked())
}

func (w *fluxWorker) LoadedModel() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.cmd == nil {
		return ""
	}
	return fmt.Sprint(w.model)
}

func (w *fluxWorker) run(request fluxWorkerRequest, confirm modelexec.ConfirmSwitch) error {
	return modelexec.Models.RunResident(w, fmt.Sprint(request.Model), confirm, func() error { return w.runRequest(request) })
}

func (w *fluxWorker) editAnimation(file *media.VideoFile, params *FluxParams, progress func(int, int), confirm modelexec.ConfirmSwitch) error {
	seed := params.Seed
	if seed < 0 {
		seed = int64(rand.Int32())
	}
	// Keep one model resident across the clip. Each request completes before
	// the next frame is staged, so the GPU only sees ordinary still edits.
	return modelexec.Models.RunResident(w, fmt.Sprint(params.Model), confirm, func() error {
		// Time inside the resident slot, excluding queue, confirmation and upload.
		start := time.Now()
		var workerTime time.Duration
		var frames, requests int
		report := func(frame, total int) {
			frames = frame
			progress(frame, total)
		}
		run := func(req fluxWorkerRequest) error {
			t := time.Now()
			err := w.runRequest(req)
			workerTime += time.Since(t)
			requests++
			return err
		}
		command := ".sedit"
		if params.Model == FluxKlein {
			command = ".sedit2"
		}
		var err error
		if params.Fast && params.Model == FluxKlein {
			command = ".sedit2hack"
			err = editFastFrames(file, params, seed, report, run)
		} else {
			err = file.EditRGBFrames(func(input, output string, frame, total int) error {
				report(frame, total)
				request := newFluxWorkerRequest(params, output, "", input)
				request.Seed = seed
				return run(request)
			})
		}
		if err == nil && frames > 0 {
			elapsed := time.Since(start)
			slog.Info(fmt.Sprintf("%s animation: %d frames, %d worker calls, %d steps, %.2fs total (%.3fs/frame), %.2fs worker, %.2fs other",
				command, frames, requests, params.Steps, elapsed.Seconds(), elapsed.Seconds()/float64(frames),
				workerTime.Seconds(), (elapsed - workerTime).Seconds()))
		}
		return err
	})
}

// editFastFrames exchanges packed RGBA with the resident worker. The seed,
// prompt and geometry are fixed for the clip, so exact repeats need no inference.
func editFastFrames(file *media.VideoFile, params *FluxParams, seed int64, progress func(int, int), run func(fluxWorkerRequest) error) error {
	input := filepath.Join(file.WorkDir, "frame.rgba")
	output := filepath.Join(file.WorkDir, "edit.rgba")
	req := newFluxWorkerRequest(params, output, "", input)
	req.Seed = seed
	var previous []byte
	var result *image.NRGBA
	return file.EditRawFrames(func(src *image.NRGBA, frame, total int) (*image.NRGBA, error) {
		progress(frame, total)
		size := [2]int{src.Rect.Dx(), src.Rect.Dy()}
		if result != nil && *req.FrameSize == size && bytes.Equal(previous, src.Pix) {
			if frame == total && req.FrameCache == "reuse" {
				// A repeated final frame needs no inference, but its clip
				// can still own several GiB on the resident worker.
				req.FrameCache = "release"
				return result, run(req)
			}
			return result, nil
		}
		if err := os.WriteFile(input, src.Pix, 0600); err != nil {
			return nil, err
		}
		req.FrameSize = &size
		if !params.Exact && total > 1 {
			req.FrameCache = "reuse"
			if frame == total {
				req.FrameCache = "last"
			}
		}
		if err := run(req); err != nil {
			return nil, err
		}
		pixels, err := os.ReadFile(output)
		if err != nil {
			return nil, err
		}
		width, height := size[0], size[1]
		if req.Width != 0 {
			width = req.Width
		}
		if req.Height != 0 {
			height = req.Height
		}
		if width > len(pixels)/4/height || len(pixels) != width*height*4 {
			return nil, fmt.Errorf("invalid raw Klein output size for %dx%d", width, height)
		}
		// Spilled input frames share a scratch buffer that the next read overwrites.
		previous = append(previous[:0], src.Pix...)
		result = &image.NRGBA{Pix: pixels, Stride: width * 4, Rect: image.Rect(0, 0, width, height)}
		return result, nil
	})
}

func (w *fluxWorker) runRequest(request fluxWorkerRequest) error {
	if request.Model != FluxSchnell && request.Model != FluxKlein {
		return fmt.Errorf("unknown FLUX model: %d", request.Model)
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	// Hold the same lock through generation, teardown, and startup. Wait for
	// the old Python process to exit and release CUDA before starting another.
	if w.cmd != nil && w.model != request.Model {
		if err := w.stopLocked(); err != nil {
			return fmt.Errorf("unload previous FLUX model: %w", err)
		}
	}
	if w.cmd == nil {
		if err := w.startLocked(request.Model); err != nil {
			return err
		}
	}
	if err := json.NewEncoder(w.stdin).Encode(request); err != nil {
		return w.failLocked(fmt.Errorf("send FLUX worker request: %w", err))
	}
	for {
		line, err := w.stdout.ReadString('\n')
		if err != nil {
			return w.failLocked(fmt.Errorf("read FLUX worker response: %w", err))
		}
		prefixIndex := strings.Index(line, fluxWorkerResponsePrefix)
		if prefixIndex < 0 {
			_, _ = io.WriteString(os.Stdout, line)
			continue
		}
		if prefixIndex > 0 {
			_, _ = io.WriteString(os.Stdout, line[:prefixIndex])
		}
		var response fluxWorkerResponse
		if err := json.Unmarshal([]byte(strings.TrimSpace(line[prefixIndex+len(fluxWorkerResponsePrefix):])), &response); err != nil {
			return w.failLocked(fmt.Errorf("decode FLUX worker response: %w", err))
		}
		if !response.OK {
			if response.Error == "" {
				response.Error = "generation failed"
			}
			return w.failLocked(fmt.Errorf("FLUX worker: %s", response.Error))
		}
		return nil
	}
}

func (w *fluxWorker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.stopLocked()
}
