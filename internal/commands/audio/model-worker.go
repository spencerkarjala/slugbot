package audio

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

	modelexec "slugbot/internal/exec"
	"slugbot/internal/io/slog"
)

func audioWorkerCommand(projectDir string) *exec.Cmd {
	// Own the Python process directly so a forced shutdown releases its model.
	cmd := exec.Command("./.venv/bin/python", "generate.py", "--worker")
	cmd.Dir = projectDir
	return cmd
}

type audioWorkerResponse struct {
	OK    bool   `json:"ok"`
	Error string `json:"error"`
}

type synchronizedTailWriter struct {
	mu   sync.Mutex
	tail tailWriter
}

func newSynchronizedTailWriter(max int) *synchronizedTailWriter {
	return &synchronizedTailWriter{tail: tailWriter{max: max}}
}

func (w *synchronizedTailWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.tail.Write(p)
}

func (w *synchronizedTailWriter) Reset() {
	w.mu.Lock()
	w.tail.buf = nil
	w.mu.Unlock()
}

func (w *synchronizedTailWriter) String() string {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.tail.String()
}

type audioWorker[Model ~string] struct {
	name           string
	responsePrefix string
	mu             sync.Mutex
	commandFactory func(projectDir string) *exec.Cmd
	cmd            *exec.Cmd
	stdin          io.WriteCloser
	stdout         *bufio.Reader
	model          Model
	tail           *synchronizedTailWriter
}

func newAudioWorker[Model ~string](name, responsePrefix string, factory func(projectDir string) *exec.Cmd) *audioWorker[Model] {
	return &audioWorker[Model]{
		name:           name,
		responsePrefix: responsePrefix,
		commandFactory: factory,
		tail:           newSynchronizedTailWriter(stableAudio3TailBytes),
	}
}

func (w *audioWorker[Model]) startLocked(projectDir string) error {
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
	cmd.Stderr = io.MultiWriter(os.Stderr, w.tail)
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

func (w *audioWorker[Model]) stopLocked() error {
	if w.cmd == nil {
		return nil
	}
	err := modelexec.StopModelWorker(w.cmd, w.stdin)
	w.cmd = nil
	w.stdin = nil
	w.stdout = nil
	w.model = ""
	if err != nil {
		return fmt.Errorf("stop %s worker: %w", w.name, err)
	}
	return nil
}

func (w *audioWorker[Model]) logTail() {
	if captured := strings.TrimSpace(w.tail.String()); captured != "" {
		slog.Error(fmt.Sprintf("%s worker output (tail):\n%s", w.name, captured))
	}
}

func (w *audioWorker[Model]) failLocked(err error) error {
	w.logTail()
	if stopErr := w.stopLocked(); stopErr != nil {
		return errors.Join(err, stopErr)
	}
	return err
}

func (w *audioWorker[Model]) runModel(projectDir string, model Model, request any) error {
	return modelexec.Models.RunResident(w, func() error { return w.runRequest(projectDir, model, request) })
}

func (w *audioWorker[Model]) runRequest(projectDir string, model Model, request any) error {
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

		var response audioWorkerResponse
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

func (w *audioWorker[Model]) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.stopLocked()
}
