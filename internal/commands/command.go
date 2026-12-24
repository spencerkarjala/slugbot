package commands

import (
	"errors"
	"fmt"
	"io"
	"mime"
	"os"
	"path/filepath"
	"time"

	"slugbot/internal/discord"
	"slugbot/internal/io/slog"

	"github.com/bwmarrin/discordgo"
)

type Command struct {
	Session          *discordgo.Session
	Message          *discordgo.MessageCreate
	Edited           bool
	replies          []*discordgo.Message
	lastReply        *discordgo.Message
	confirmedPrompts []string
}

func (c *Command) SetContext(ctx Command) {
	*c = ctx
}

func (c *Command) StartProgress(text string) (*discord.FilePollMessage, error) {
	if c.Edited {
		return &discord.FilePollMessage{OnStop: c.deleteConfirmedPrompts}, nil
	}
	progress, err := discord.NewFilePollMessage(discord.ConcreteSession{Session: c.Session}, c.Message.ChannelID, c.Message.ID, time.Second)
	if err != nil {
		return nil, err
	}
	if err := progress.Start(text); err != nil {
		return nil, err
	}
	progress.OnStop = c.deleteConfirmedPrompts
	return progress, nil
}

// PrepareEdit collects reusable replies in delivery order and marks the first
// one as editing while its replacement is queued or running.
func (c *Command) PrepareEdit() error {
	const window = 10
	c.Session.State.RLock()
	self := c.Session.State.User
	c.Session.State.RUnlock()
	if self == nil {
		return fmt.Errorf("missing bot identity")
	}
	messages, err := c.Session.ChannelMessages(c.Message.ChannelID, window, "", c.Message.ID, "")
	if err != nil {
		return err
	}
	// Discord returns the page newest first.
	for i := len(messages) - 1; i >= 0; i-- {
		m := messages[i]
		if m.Author != nil && m.Author.ID == self.ID && m.Type == discordgo.MessageTypeReply &&
			m.MessageReference != nil && m.MessageReference.MessageID == c.Message.ID && m.Content != switchPrompt {
			c.replies = append(c.replies, m)
		}
	}
	for len(c.replies) > 0 {
		id := c.replies[0].ID
		// A text-only edit leaves the previous generation's attachments visible.
		_, err := c.Session.ChannelMessageEdit(c.Message.ChannelID, id, "Editing...")
		if isUnknownMessage(err) {
			c.replies = c.replies[1:]
			continue
		}
		if err != nil {
			slog.Warn("could not show editing status on ", id, ": ", err)
		}
		break
	}
	return nil
}

func isUnknownMessage(err error) bool {
	var restErr *discordgo.RESTError
	return errors.As(err, &restErr) && restErr.Message != nil && restErr.Message.Code == discordgo.ErrCodeUnknownMessage
}

func (c *Command) Reply(content string) error {
	return c.send(content, "", nil, false)
}

func (c *Command) ReplyFile(path, name string) error {
	return c.ReplyFileWithContent("", path, name)
}

func (c *Command) ReplyFileWithContent(content, path, name string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return c.ReplyAttachment(content, name, f)
}

func (c *Command) ReplyAttachment(content, name string, reader io.ReadSeeker) error {
	return c.send(content, name, reader, false)
}

func (c *Command) send(content, name string, reader io.ReadSeeker, keepAttachments bool) error {
	var files []*discordgo.File
	if reader != nil {
		files = []*discordgo.File{{Name: name, ContentType: mime.TypeByExtension(filepath.Ext(name)), Reader: reader}}
	}
	for len(c.replies) > 0 || c.lastReply != nil {
		// Reuse matching replies in order. Extra batch files share the last reply.
		appendToLast := len(c.replies) == 0
		var id string
		if appendToLast {
			id = c.lastReply.ID
		} else {
			id = c.replies[0].ID
		}
		edit := discordgo.NewMessageEdit(c.Message.ChannelID, id)
		if !appendToLast || content != "" {
			edit.Content = &content
		}
		edit.Files = files
		if !keepAttachments {
			attachments := []*discordgo.MessageAttachment{}
			if appendToLast {
				attachments = append(attachments, c.lastReply.Attachments...)
			}
			if reader != nil {
				attachments = append(attachments, &discordgo.MessageAttachment{ID: "0", Filename: name})
			}
			edit.Attachments = &attachments
		}
		reply, err := c.Session.ChannelMessageEditComplex(edit)
		if err != nil && !isUnknownMessage(err) {
			return err
		}
		if !appendToLast {
			c.replies = c.replies[1:]
		}
		if err == nil {
			c.lastReply = reply
			return nil
		}
		// Discord confirmed the target was deleted during generation.
		if appendToLast {
			c.lastReply = nil
		}
		if reader != nil {
			if _, err := reader.Seek(0, io.SeekStart); err != nil {
				return err
			}
		}
	}
	reply, err := c.Session.ChannelMessageSendComplex(c.Message.ChannelID, &discordgo.MessageSend{
		Content: content, Files: files, Reference: c.Message.Reference(),
	})
	if c.Edited && err == nil {
		c.lastReply = reply
	}
	return err
}

func (c *Command) HandleError(err error) {
	if errors.Is(err, errSwitchCanceled) {
		// Undo PrepareEdit's temporary status without touching the old upload.
		if len(c.replies) > 0 && c.lastReply == nil {
			previous := c.replies[0]
			if _, err := c.Session.ChannelMessageEdit(c.Message.ChannelID, previous.ID, previous.Content); err != nil && !isUnknownMessage(err) {
				slog.Warn("could not restore reply after model switch cancellation: ", err)
			}
		}
		return
	}
	// Keep the last successful generation available when a revision fails.
	if sendErr := c.send("Error occurred while processing: "+err.Error(), "", nil, true); sendErr != nil {
		slog.Error("could not deliver command error: ", sendErr, " (", err, ")")
	}
}

type CommandHandler interface {
	SetContext(Command)
	Usage() string
	Validate() error
	Apply() error
	HandleError(error)
}
