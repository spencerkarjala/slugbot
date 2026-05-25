// Package macro implements the .smacro Discord command for managing
// per-user prompt macros. All parsing/validation logic lives in
// internal/users; this package is purely the Discord adapter.
package macro

import (
	"errors"
	"fmt"
	"strings"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/commands"
	"slugbot/internal/users"
)

const Prefix = ".smacro"

const Usage = "```\n" +
	".smacro set <tag> <expansion>\n" +
	".smacro rm <tag>\n" +
	".smacro show <tag>\n" +
	".smacro list\n" +
	".smacro steal @user\n" +
	".smacro help\n" +
	"```"

// Command implements commands.CommandHandler. The Store is injected by the
// caller (typically a closure in cmd/slugbot/main.go's commandHandlers map).
type Command struct {
	commands.Command
	Store *users.Store
}

func (c *Command) Usage() string { return Usage }

func (c *Command) Validate() error {
	if c.Session == nil {
		return errors.New("invalid session reference")
	}
	if c.Message == nil {
		return errors.New("invalid message reference")
	}
	if c.Store == nil {
		return errors.New(".smacro command is missing its user store")
	}
	return nil
}

func (c *Command) Apply() error {
	if err := c.Validate(); err != nil {
		return err
	}

	authorID := c.Message.Author.ID
	parts := strings.Fields(strings.TrimSpace(c.Message.Content))
	if len(parts) < 2 {
		return c.reply(Usage)
	}

	switch parts[1] {
	case "help", "--help", "-h":
		return c.reply(Usage)
	case "set":
		return c.handleSet(authorID, parts)
	case "rm", "remove", "delete":
		return c.handleRm(authorID, parts)
	case "list", "ls":
		return c.handleList(authorID)
	case "show", "get":
		return c.handleShow(authorID, parts)
	case "steal":
		return c.handleSteal(authorID)
	default:
		return c.reply(Usage)
	}
}

func (c *Command) handleSet(authorID string, parts []string) error {
	if len(parts) < 4 {
		return c.reply(Usage)
	}
	tag := parts[2]
	value := strings.Join(parts[3:], " ")
	if err := c.Store.SetMacro(authorID, tag, value); err != nil {
		return c.reply(err.Error())
	}
	return c.reply(fmt.Sprintf("Set `!%s` → `%s`", tag, value))
}

func (c *Command) handleRm(authorID string, parts []string) error {
	if len(parts) != 3 {
		return c.reply(Usage)
	}
	tag := parts[2]
	if err := c.Store.RemoveMacro(authorID, tag); err != nil {
		return c.reply(err.Error())
	}
	return c.reply(fmt.Sprintf("Removed `!%s`", tag))
}

func (c *Command) handleList(authorID string) error {
	tags := c.Store.SortedMacroTags(authorID)
	if len(tags) == 0 {
		return c.reply("(no macros)")
	}
	macros := c.Store.Macros(authorID)
	var b strings.Builder
	b.WriteString("```\n")
	for _, t := range tags {
		fmt.Fprintf(&b, "!%-16s  %s\n", t, macros[t])
	}
	b.WriteString("```")
	return c.reply(b.String())
}

func (c *Command) handleSteal(authorID string) error {
	if len(c.Message.Mentions) == 0 {
		return c.reply(Usage)
	}
	target := c.Message.Mentions[0]
	added, skipped, err := c.Store.CopyMacrosFrom(authorID, target.ID)
	if err != nil {
		return c.reply(err.Error())
	}
	if len(added) == 0 && len(skipped) == 0 {
		return c.reply(fmt.Sprintf("%s has no macros", target.Username))
	}
	var b strings.Builder
	if len(added) > 0 {
		fmt.Fprintf(&b, "Stole %d: %s\n", len(added), strings.Join(added, ", "))
	}
	if len(skipped) > 0 {
		fmt.Fprintf(&b, "Skipped %d (already had): %s", len(skipped), strings.Join(skipped, ", "))
	}
	return c.reply(strings.TrimSpace(b.String()))
}

func (c *Command) handleShow(authorID string, parts []string) error {
	if len(parts) != 3 {
		return c.reply(Usage)
	}
	tag := parts[2]
	if err := users.ValidateMacroTag(tag); err != nil {
		return c.reply(err.Error())
	}
	macros := c.Store.Macros(authorID)
	body, ok := macros[tag]
	if !ok {
		return c.reply(fmt.Sprintf("No macro `!%s`", tag))
	}
	return c.reply(fmt.Sprintf("`!%s` → `%s`", tag, body))
}

func (c *Command) reply(msg string) error {
	ref := &discordgo.MessageReference{
		MessageID: c.Message.ID,
		ChannelID: c.Message.ChannelID,
	}
	_, err := c.Session.ChannelMessageSendReply(c.Message.ChannelID, msg, ref)
	return err
}
