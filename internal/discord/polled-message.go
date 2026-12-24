package discord

import (
	"os"
	"sync"
	"time"

	"slugbot/internal/io/slog"
	"slugbot/internal/utils"
)

// FilePollMessage ties a Discord message to a polled file. Its zero value
// disables progress reporting and gives generators an empty progress path.
type FilePollMessage struct {
	Message    *Message
	PolledFile *utils.PollableFile
	done       chan struct{}
	polling    sync.WaitGroup
	stopOnce   sync.Once
	FilePath   string
	// OnStop runs once even when an edited command has no progress message.
	OnStop func()
}

// NewFilePollMessage constructs the object.  interval is your polling interval.
func NewFilePollMessage(api SessionAPI, channelID string, replyToMessageID string, interval time.Duration) (*FilePollMessage, error) {
	msg, err := NewReplyMessage(api, channelID, replyToMessageID)
	if err != nil {
		return nil, err
	}

	done := make(chan struct{})

	pf, err := utils.NewPollableFile(interval, func(text string) {
		if err := msg.Update(text); err != nil {
			slog.Error("Failed to update message: ", err)
		}
	})
	if err != nil {
		return nil, err
	}

	return &FilePollMessage{
		Message:    msg,
		PolledFile: pf,
		done:       done,
		FilePath:   pf.File,
	}, nil
}

// Start sends the first message with initialText, then begins polling.
// After Start returns, an external process can write to fp.FilePath to drive updates to the message.
func (fpm *FilePollMessage) Start(initialText string) error {
	if fpm.Message == nil {
		return nil
	}
	if err := fpm.Message.Create(initialText); err != nil {
		return err
	}
	fpm.polling.Add(1)
	go func() {
		defer fpm.polling.Done()
		fpm.PolledFile.Start(fpm.done)
	}()
	return nil
}

func (fpm *FilePollMessage) Update(text string) error {
	if fpm.Message == nil {
		return nil
	}
	return fpm.Message.Update(text)
}

// Stop halts polling and deletes the Discord message. Safe to call multiple times.
func (fpm *FilePollMessage) Stop() error {
	var err error
	fpm.stopOnce.Do(func() {
		if fpm.OnStop != nil {
			defer fpm.OnStop()
		}
		if fpm.Message == nil {
			return
		}
		close(fpm.done)
		fpm.polling.Wait()
		// A cancelled request never reaches the worker that normally removes this file.
		_ = os.Remove(fpm.FilePath)
		err = fpm.Message.Delete()
	})
	return err
}
