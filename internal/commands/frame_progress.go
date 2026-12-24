package commands

import (
	"fmt"
	"time"

	"slugbot/internal/discord"
	"slugbot/internal/io/slog"
)

// FrameProgress has one producer (the frame loop) and one Discord sender.
// Only the sender touches the progress message, including creation and deletion.
type FrameProgress struct {
	updates chan string
	done    chan struct{}
	last    time.Time
}

func (c *Command) StartFrameProgress(text string) *FrameProgress {
	p := &FrameProgress{updates: make(chan string, 1), done: make(chan struct{})}
	go func() {
		// Stop closes done after generation, including on a cancelled switch.
		// Wait for that signal even if creating the progress message failed.
		defer func() {
			<-p.done
			c.deleteConfirmedPrompts()
		}()
		if c.Edited {
			return
		}
		select {
		case <-p.done:
			return
		default:
		}
		msg, err := discord.NewReplyMessage(discord.ConcreteSession{Session: c.Session}, c.Message.ChannelID, c.Message.ID)
		if err == nil {
			err = msg.Create(text)
		}
		if err != nil {
			slog.Warn("Could not start frame progress: ", err)
			return
		}
		p.send(msg.Update)
		if err := msg.Delete(); err != nil {
			slog.Warn("Could not remove frame progress: ", err)
		}
	}()
	return p
}

// Report never waits for an HTTP request. Replace any obsolete pending frame.
func (p *FrameProgress) Report(frame, total int) {
	if frame != total && time.Since(p.last) < 3*time.Second {
		return
	}
	p.last = time.Now()
	select {
	case <-p.updates:
	default:
	}
	p.updates <- fmt.Sprintf("Editing frame %d/%d", frame, total)
}

func (p *FrameProgress) Stop() { close(p.done) }

func (p *FrameProgress) send(update func(string) error) {
	var count int
	var elapsed, slowest time.Duration
	defer func() {
		if count != 0 {
			slog.Info(fmt.Sprintf("Animation progress: %d background updates, %s average, %s slowest",
				count, (elapsed / time.Duration(count)).Round(time.Millisecond), slowest.Round(time.Millisecond)))
		}
	}()
	for {
		select {
		case <-p.done:
			return
		case text := <-p.updates:
			// Skip pending work if Stop raced with a slow edit.
			select {
			case <-p.done:
				return
			default:
			}
			start := time.Now()
			if err := update(text); err != nil {
				slog.Warn("Could not update frame edit progress: ", err)
			}
			duration := time.Since(start)
			elapsed += duration
			slowest = max(slowest, duration)
			count++
		}
	}
}
