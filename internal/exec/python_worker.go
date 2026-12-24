package exec

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"sync"

	"slugbot/internal/io/slog"
)

func PythonWorkerCommand(projectDir string) *exec.Cmd {
	// Own the Python process directly so a forced shutdown releases its model.
	cmd := exec.Command("./.venv/bin/python", "generate.py", "--worker")
	cmd.Dir = projectDir
	return cmd
}

type WorkerResponse struct {
	OK    bool   `json:"ok"`
	Error string `json:"error"`
}

// OutputTail keeps the last 6 KB of subprocess output for failure diagnostics.
type OutputTail struct {
	mu   sync.Mutex
	tail []byte
}

func (w *OutputTail) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	const limit = 6000 // enough for the last few lines of a Python traceback
	w.tail = append(w.tail, p...)
	if len(w.tail) > limit {
		w.tail = w.tail[len(w.tail)-limit:]
	}
	return len(p), nil
}

func (w *OutputTail) Reset() {
	w.mu.Lock()
	w.tail = nil
	w.mu.Unlock()
}

func (w *OutputTail) String() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return string(w.tail)
}

// PythonWorker runs a resident generate.py subprocess. It exchanges one JSON
// request and one prefixed response at a time and releases the process on errors.
type PythonWorker[Model ~string] struct {
	name           string
	responsePrefix string
	mu             sync.Mutex
	commandFactory func(projectDir string) *exec.Cmd
	cmd            *exec.Cmd
	stdin          io.WriteCloser
	stdout         *bufio.Reader
	model          Model
	tail           OutputTail
}

func NewPythonWorker[Model ~string](name, responsePrefix string, factory func(projectDir string) *exec.Cmd) *PythonWorker[Model] {
	return &PythonWorker[Model]{
		name:           name,
		responsePrefix: responsePrefix,
		commandFactory: factory,
	}
}

func (w *PythonWorker[Model]) startLocked(projectDir string) error {
	cmd := w.commandFactory(projectDir)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("create %s worker stdin: %w", w.name, err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		stdin.Close()
		return fmt.Errorf("create %s worker stdout: %w", w.name, err)
	}
	w.tail.Reset()
	cmd.Stderr = io.MultiWriter(os.Stderr, &w.tail)
	if err := cmd.Start(); err != nil {
		stdin.Close()
		stdout.Close()
		return fmt.Errorf("start %s worker: %w", w.name, err)
	}
	w.cmd = cmd
	w.stdin = stdin
	w.stdout = bufio.NewReader(stdout)
	w.model = ""
	return nil
}

func (w *PythonWorker[Model]) stopLocked() error {
	if w.cmd == nil {
		return nil
	}
	err := StopModelWorker(w.cmd, w.stdin)
	w.cmd = nil
	w.stdin = nil
	w.stdout = nil
	w.model = ""
	if err != nil {
		return fmt.Errorf("stop %s worker: %w", w.name, err)
	}
	return nil
}

func (w *PythonWorker[Model]) logTail() {
	if captured := strings.TrimSpace(w.tail.String()); captured != "" {
		slog.Error(fmt.Sprintf("%s worker output (tail):\n%s", w.name, captured))
	}
}

func (w *PythonWorker[Model]) failLocked(err error) error {
	w.logTail()
	if stopErr := w.stopLocked(); stopErr != nil {
		return errors.Join(err, stopErr)
	}
	return err
}

// RunModel holds the shared model slot until the worker completes this request.
func (w *PythonWorker[Model]) RunModel(projectDir string, model Model, request any, confirm ConfirmSwitch) error {
	return Models.RunResident(w, string(model), confirm, func() error { return w.runRequest(projectDir, model, request) })
}

func (w *PythonWorker[Model]) runRequest(projectDir string, model Model, request any) error {
	w.mu.Lock()
	defer w.mu.Unlock()

	// Exit the old process before loading a different checkpoint.
	if w.cmd != nil && w.model != "" && w.model != model {
		if err := w.stopLocked(); err != nil {
			return err
		}
	}
	if w.cmd == nil {
		if err := w.startLocked(projectDir); err != nil {
			return err
		}
	}

	w.tail.Reset()
	if err := json.NewEncoder(w.stdin).Encode(request); err != nil {
		return w.failLocked(fmt.Errorf("send %s worker request: %w", w.name, err))
	}

	for {
		line, err := w.stdout.ReadString('\n')
		if err != nil {
			return w.failLocked(fmt.Errorf("read %s worker response: %w", w.name, err))
		}
		prefixIndex := strings.Index(line, w.responsePrefix)
		if prefixIndex < 0 {
			_, _ = io.WriteString(os.Stdout, line)
			continue
		}
		if prefixIndex > 0 {
			_, _ = io.WriteString(os.Stdout, line[:prefixIndex])
		}

		var response WorkerResponse
		payload := strings.TrimSpace(line[prefixIndex+len(w.responsePrefix):])
		if err := json.Unmarshal([]byte(payload), &response); err != nil {
			return w.failLocked(fmt.Errorf("decode %s worker response: %w", w.name, err))
		}
		if !response.OK {
			if response.Error == "" {
				response.Error = "generation failed"
			}
			return w.failLocked(fmt.Errorf("%s worker: %s", w.name, response.Error))
		}
		w.model = model
		return nil
	}
}

func (w *PythonWorker[Model]) LoadedModel() string {
	return string(w.CurrentModel())
}

// CurrentModel returns the resident model, or the empty string after a failure or shutdown.
func (w *PythonWorker[Model]) CurrentModel() Model {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.model
}

func (w *PythonWorker[Model]) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.stopLocked()
}
