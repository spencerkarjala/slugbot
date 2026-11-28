package exec

import (
	"errors"
	"fmt"
	"io"
	"os/exec"
	"sync"
	"time"
)

// ModelWorker is a persistent subprocess that can release its model by exiting.
type ModelWorker interface {
	Close() error
}

// Models coordinates model subprocesses in the bot.
var Models ModelRunner

type ModelRunner struct {
	mu       sync.Mutex
	resident ModelWorker
	closed   bool
}

// RunResident keeps the worker available for reuse after its request finishes.
func (r *ModelRunner) RunResident(worker ModelWorker, run func() error) error {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.closed {
		return errors.New("model runner is shut down")
	}
	if r.resident != worker {
		if err := r.stopResident(); err != nil {
			return err
		}
		r.resident = worker
	}
	return run()
}

// RunTransient releases the resident worker and holds the slot until the
// one-shot subprocess exits.
func (r *ModelRunner) RunTransient(run func() error) error {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.closed {
		return errors.New("model runner is shut down")
	}
	if err := r.stopResident(); err != nil {
		return err
	}
	return run()
}

func (r *ModelRunner) Shutdown() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.closed = true
	return r.stopResident()
}

func (r *ModelRunner) stopResident() error {
	if r.resident == nil {
		return nil
	}
	if err := r.resident.Close(); err != nil {
		return fmt.Errorf("release resident model: %w", err)
	}
	r.resident = nil
	return nil
}

// StopModelWorker asks a directly launched Python worker to exit and waits for
// it to release its model, killing it if it does not respond to EOF.
func StopModelWorker(cmd *exec.Cmd, stdin io.Closer) error {
	_ = stdin.Close()
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	timer := time.NewTimer(10 * time.Second)
	defer timer.Stop()
	select {
	case err := <-done:
		return err
	case <-timer.C:
		_ = cmd.Process.Kill()
		return errors.Join(errors.New("worker did not exit after stdin closed"), <-done)
	}
}
