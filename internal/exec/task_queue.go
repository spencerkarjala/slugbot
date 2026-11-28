package exec

import (
	"sync"
)

type Task interface {
	Apply() error
	HandleError(error)
	Prompt() string
}

type queuedTask struct {
	Task
	done chan struct{}
}

type TaskQueue struct {
	queue   []queuedTask
	mutex   sync.Mutex
	running bool
}

func NewTaskQueue() *TaskQueue {
	return &TaskQueue{
		queue:   make([]queuedTask, 0),
		running: false,
	}
}

func (q *TaskQueue) Enqueue(task Task) <-chan struct{} {
	q.mutex.Lock()
	defer q.mutex.Unlock()

	done := make(chan struct{})
	q.queue = append(q.queue, queuedTask{Task: task, done: done})
	if !q.running {
		q.running = true
		go q.runLoop()
	}
	return done
}

func (q *TaskQueue) runLoop() {
	for {
		q.mutex.Lock()
		if len(q.queue) == 0 {
			q.running = false
			q.mutex.Unlock()
			return
		}
		task := q.queue[0]
		q.queue = q.queue[1:]
		q.mutex.Unlock()

		if err := task.Apply(); err != nil {
			task.HandleError(err)
		}
		close(task.done)
	}
}
