package exec

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"sync"
	"time"

	"slugbot/internal/io/slog"
)

// Models is the bot's one model slot, including one-shot jobs.
var Models = ModelRunner{idle: workerIdle()}

func workerIdle() time.Duration {
	if s := os.Getenv("SLUGBOT_WORKER_IDLE"); s != "" {
		if d, err := time.ParseDuration(s); err == nil && d >= 0 {
			return d
		}
		fmt.Fprintln(os.Stderr, "invalid SLUGBOT_WORKER_IDLE, using 1m")
	}
	return time.Minute
}

type ModelRunner struct {
	mu       sync.Mutex
	resident *resident
	closed   bool
	idle     time.Duration
	timer    *time.Timer
}

// A model outlives individual Python interpreters. Only the runner changes
// ownership, always after reaping the last process with an imported mapping.
type resident struct {
	worker  *Worker
	model   string
	process *pythonProcess
	weights weightStore
}

// ConfirmSwitch runs before any resources are released.
type ConfirmSwitch func() error

// ModelJob may send multiple requests while the same weights are mapped.
type ModelJob func(send func(any) error) error

// Run holds the slot for the whole operation, including all frames of a clip.
func (w *Worker) Run(model string, start func() *exec.Cmd, confirm ConfirmSwitch, job ModelJob) error {
	return Models.run(w, model, start, confirm, job)
}

func (r *ModelRunner) run(w *Worker, model string, start func() *exec.Cmd, confirm ConfirmSwitch, job ModelJob) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return errors.New("model runner is shut down")
	}
	s := r.resident
	if s != nil && (s.worker != w || s.model != model) {
		if err := confirm(); err != nil {
			return err
		}
		if err := r.stopResident(); err != nil {
			return err
		}
		s = nil
	}
	if w == nil {
		return job(nil)
	}
	if s == nil {
		s = &resident{worker: w, model: model}
		r.resident = s
	}
	r.cancelTimer()
	// Delay startup until the first actual request (a clip may fail to decode).
	err := job(func(req any) error {
		if s.process == nil {
			p, err := startPython(start())
			if err != nil {
				return fmt.Errorf("start %s worker: %w", w.Name, err)
			}
			s.process = p
		}
		return s.exchange(req)
	})
	if err != nil || s.process == nil {
		return errors.Join(err, r.stopResident())
	}
	r.scheduleIdle(s)
	return nil
}

func (r *ModelRunner) scheduleIdle(s *resident) {
	// A queued timeout may already be waiting on mu when a new job begins.
	var timer *time.Timer
	timer = time.AfterFunc(r.idle, func() {
		r.mu.Lock()
		defer r.mu.Unlock()
		if r.timer != timer {
			return
		}
		r.timer = nil
		err := s.stopProcess()
		if err != nil || len(s.weights) == 0 {
			err = errors.Join(err, r.stopResident())
		} else {
			var total int64
			for _, block := range s.weights {
				total += block.spec.Size
			}
			slog.Info(fmt.Sprintf("%s %s idle, Python exited, Go retains %.2f GiB in VRAM", s.worker.Name, s.model, float64(total)/(1<<30)))
		}
		if err != nil {
			slog.Error("retiring idle worker:", err)
		}
	})
	r.timer = timer
}

func (r *ModelRunner) cancelTimer() {
	if r.timer != nil {
		r.timer.Stop()
		r.timer = nil
	}
}

func (r *ModelRunner) RunTransient(confirm ConfirmSwitch, run func() error) error {
	return r.run(nil, "", nil, confirm, func(func(any) error) error { return run() })
}

func (r *ModelRunner) Shutdown() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.closed = true
	return r.stopResident()
}

func (r *ModelRunner) stopResident() error {
	r.cancelTimer()
	s := r.resident
	if s == nil {
		return nil
	}
	r.resident = nil
	err := s.stopProcess()
	return errors.Join(err, s.weights.close())
}

func (w *Worker) Close() error {
	Models.mu.Lock()
	defer Models.mu.Unlock()
	if s := Models.resident; s != nil && s.worker == w {
		return Models.stopResident()
	}
	return nil
}

func (w *Worker) LoadedModel() string {
	Models.mu.Lock()
	defer Models.mu.Unlock()
	if s := Models.resident; s != nil && s.worker == w {
		return s.model
	}
	return ""
}
