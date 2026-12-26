package exec

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"slugbot/internal/io/slog"
)

func PythonWorkerCommand(projectDir string) *exec.Cmd {
	// Own the importer directly so shutdown can wait for it to exit.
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

// Worker identifies a protocol. All live processes and weights belong to Models.
type Worker struct{ Name, ResponsePrefix string }

type PythonWorker[Model ~string] struct {
	Worker
	commandFactory func(string) *exec.Cmd
}

func NewPythonWorker[Model ~string](name, prefix string, factory func(string) *exec.Cmd) *PythonWorker[Model] {
	return &PythonWorker[Model]{Worker: Worker{name, prefix}, commandFactory: factory}
}

func (w *PythonWorker[Model]) CurrentModel() Model { return Model(w.LoadedModel()) }

func (w *PythonWorker[Model]) RunModel(dir string, model Model, request any, confirm ConfirmSwitch) error {
	return w.Run(string(model), func() *exec.Cmd { return w.commandFactory(dir) }, confirm, func(send func(any) error) error { return send(request) })
}

type pythonProcess struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stdout *bufio.Reader
	tail   OutputTail
}

func startPython(cmd *exec.Cmd) (*pythonProcess, error) {
	// Only managed workers import the common Python CUDA client. Standalone
	// scripts retain their native loaders and CLI behavior.
	root, err := filepath.Abs(filepath.Join(cmd.Dir, ".."))
	if err != nil {
		return nil, err
	}
	if extra := os.Getenv("PYTHONPATH"); extra != "" {
		root += string(os.PathListSeparator) + extra
	}
	cmd.Env = append(cmd.Environ(), "SLUGBOT_WEIGHT_STORE=1", "PYTHONPATH="+root)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		stdin.Close()
		return nil, err
	}
	p := &pythonProcess{cmd: cmd, stdin: stdin, stdout: bufio.NewReader(stdout)}
	cmd.Stderr = io.MultiWriter(os.Stderr, &p.tail)
	if err := cmd.Start(); err != nil {
		stdin.Close()
		stdout.Close()
		return nil, err
	}
	return p, nil
}

func (s *resident) stopProcess() error {
	p := s.process
	if p == nil {
		return nil
	}
	s.process = nil
	_ = p.stdin.Close()
	done := make(chan error, 1)
	go func() { done <- p.cmd.Wait() }()
	timer := time.NewTimer(10 * time.Second)
	defer timer.Stop()
	select {
	case err := <-done:
		return err
	case <-timer.C:
		_ = p.cmd.Process.Kill()
		return errors.Join(errors.New("worker did not exit after stdin closed"), <-done)
	}
}

func (s *resident) exchange(request any) error {
	p := s.process
	p.tail.Reset()
	if err := s.send(request); err != nil {
		if tail := strings.TrimSpace(p.tail.String()); tail != "" {
			slog.Error(fmt.Sprintf("%s worker output (tail):\n%s", s.worker.Name, tail))
		}
		return fmt.Errorf("%s worker: %w", s.worker.Name, err)
	}
	return nil
}

func (s *resident) send(request any) error {
	p := s.process
	enc := json.NewEncoder(p.stdin)
	if err := enc.Encode(request); err != nil {
		return fmt.Errorf("send request: %w", err)
	}
	for {
		line, err := p.stdout.ReadString('\n')
		if err != nil {
			return fmt.Errorf("read response: %w", err)
		}
		if payload, ok := strings.CutPrefix(line, weightPrefix); ok {
			reply, err := s.weights.reserve([]byte(payload))
			if err != nil {
				return err
			}
			if err := enc.Encode(reply); err != nil {
				return err
			}
			continue
		}
		before, payload, found := strings.Cut(line, s.worker.ResponsePrefix)
		_, _ = io.WriteString(os.Stdout, before)
		if !found {
			continue
		}
		var response WorkerResponse
		if err := json.Unmarshal([]byte(payload), &response); err != nil {
			return fmt.Errorf("decode response: %w", err)
		}
		if !response.OK {
			if response.Error == "" {
				response.Error = "generation failed"
			}
			return errors.New(response.Error)
		}
		return nil
	}
}
