package commands

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/io/slog"
)

const (
	switchYes    = "✅"
	switchNo     = "❌"
	switchPrompt = "This will switch models, are you sure? React within 10 seconds. " + switchYes + " to continue, " + switchNo + " to cancel."
)

var errSwitchCanceled = errors.New("model switch canceled")

// ConfirmModelSwitch waits on the queue goroutine. The gateway stays free to
// deliver reactions, including ones received while we add our own reactions.
func (c *Command) ConfirmModelSwitch() error {
	return c.confirmModelSwitch(10*time.Second, c.Session.AddHandler)
}

func (c *Command) confirmModelSwitch(timeout time.Duration, addHandler func(any) func()) error {
	if c.Message.Author == nil || c.Message.Author.ID == "" {
		return errors.New("missing model switch requester")
	}
	channel, author := c.Message.ChannelID, c.Message.Author.ID
	prompt, err := c.Session.ChannelMessageSendReply(channel, switchPrompt, c.Message.Reference())
	if err != nil {
		return fmt.Errorf("send model switch confirmation: %w", err)
	}

	deadline := time.Now().Add(timeout)
	ctx, cancel := context.WithDeadline(context.Background(), deadline)
	defer cancel()
	choice := make(chan string, 1)
	remove := addHandler(func(_ *discordgo.Session, e *discordgo.MessageReactionAdd) {
		if e.ChannelID != channel || e.MessageID != prompt.ID || e.UserID != author ||
			e.Emoji.ID != "" || (e.Emoji.Name != switchYes && e.Emoji.Name != switchNo) || !time.Now().Before(deadline) {
			return
		}
		select {
		case choice <- e.Emoji.Name:
		default:
		}
	})
	defer remove()

	for _, emoji := range []string{switchYes, switchNo} {
		if err := c.Session.MessageReactionAdd(channel, prompt.ID, emoji, discordgo.WithContext(ctx)); err != nil {
			// No usable confirmation. Fail closed and remove the partial prompt.
			_ = c.Session.ChannelMessageDelete(channel, prompt.ID)
			if ctx.Err() != nil {
				return errSwitchCanceled
			}
			return fmt.Errorf("add model switch reaction: %w", err)
		}
	}

	var answer string
	select {
	case answer = <-choice:
	case <-ctx.Done():
	}
	opposite := switchYes
	if answer == switchYes {
		opposite = switchNo
	}
	// Reaction cleanup is cosmetic. Bound it separately, even after a timeout.
	cleanup, stop := context.WithTimeout(context.Background(), 2*time.Second)
	defer stop()
	if err := c.Session.MessageReactionRemove(channel, prompt.ID, opposite, "@me", discordgo.WithContext(cleanup)); err != nil {
		slog.Warn("could not remove model switch reaction: ", err)
	}
	if answer != switchYes {
		return errSwitchCanceled
	}
	c.confirmedPrompts = append(c.confirmedPrompts, prompt.ID)
	return nil
}

func (c *Command) deleteConfirmedPrompts() {
	for _, id := range c.confirmedPrompts {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		err := c.Session.ChannelMessageDelete(c.Message.ChannelID, id, discordgo.WithContext(ctx))
		cancel()
		if err != nil && !isUnknownMessage(err) {
			slog.Warn("could not delete model switch prompt: ", err)
		}
	}
	c.confirmedPrompts = nil
}
