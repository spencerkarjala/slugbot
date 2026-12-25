package debug

import (
	"fmt"
	"strings"

	"slugbot/internal/commands"

	"github.com/bwmarrin/discordgo"
)

type InspectCommand struct {
	commands.Command
}

func (c *InspectCommand) Usage() string {
	return "Usage: `.sdebug` (reply to a message)"
}

func (c *InspectCommand) Validate() error {
	if c.Session == nil || c.Message == nil {
		return fmt.Errorf("invalid session or message")
	}
	if c.Message.MessageReference == nil {
		return fmt.Errorf("%s", c.Usage())
	}
	return nil
}

func (cmd *InspectCommand) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	ref, err := cmd.Session.ChannelMessage(cmd.Message.ChannelID, cmd.Message.MessageReference.MessageID)
	if err != nil {
		return fmt.Errorf("failed to fetch replied-to message: %w", err)
	}

	body := formatMessage(ref)
	out := "```\n" + body + "```"
	const maxLen = 1990
	if len(out) > maxLen {
		out = out[:maxLen-len("\n... (truncated)\n```")] + "\n... (truncated)\n```"
	}

	return cmd.Reply(out)
}

func formatMessage(m *discordgo.Message) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Message id=%s\n", m.ID)
	if m.Author != nil {
		fmt.Fprintf(&sb, "Author:    %s (id=%s, bot=%t)\n", m.Author.Username, m.Author.ID, m.Author.Bot)
	}
	formatBody(&sb, m)
	return sb.String()
}

func formatBody(sb *strings.Builder, m *discordgo.Message) {
	if m.Content != "" {
		snippet := m.Content
		if len(snippet) > 200 {
			snippet = snippet[:200] + "..."
		}
		fmt.Fprintf(sb, "Content:   %q\n", snippet)
	}

	fmt.Fprintf(sb, "\nAttachments (%d):\n", len(m.Attachments))
	for i, a := range m.Attachments {
		fmt.Fprintf(sb, "  [%d] filename=%s\n      content_type=%q size=%d\n      url=%s\n", i, a.Filename, a.ContentType, a.Size, a.URL)
	}

	fmt.Fprintf(sb, "\nEmbeds (%d):\n", len(m.Embeds))
	for i, e := range m.Embeds {
		fmt.Fprintf(sb, "  [%d] type=%q url=%s\n", i, e.Type, e.URL)
		if e.Image != nil {
			fmt.Fprintf(sb, "      image: url=%s proxy=%s\n", e.Image.URL, e.Image.ProxyURL)
		}
		if e.Video != nil {
			fmt.Fprintf(sb, "      video: url=%s\n", e.Video.URL)
		}
		if e.Thumbnail != nil {
			fmt.Fprintf(sb, "      thumb: url=%s proxy=%s\n", e.Thumbnail.URL, e.Thumbnail.ProxyURL)
		}
	}

	fmt.Fprintf(sb, "\nComponents (%d):\n", len(m.Components))
	for i, c := range m.Components {
		formatComponent(sb, c, 1, i)
	}

	for i, snapshot := range m.MessageSnapshots {
		if snapshot.Message != nil {
			fmt.Fprintf(sb, "\nForwarded message [%d]\n", i)
			formatBody(sb, snapshot.Message)
		}
	}
}

func formatComponent(sb *strings.Builder, c discordgo.MessageComponent, depth, idx int) {
	indent := strings.Repeat("  ", depth)
	if c == nil {
		fmt.Fprintf(sb, "%s[%d] <nil>\n", indent, idx)
		return
	}
	switch v := c.(type) {
	case *discordgo.Container:
		fmt.Fprintf(sb, "%s[%d] Container (%d children)\n", indent, idx, len(v.Components))
		for j, child := range v.Components {
			formatComponent(sb, child, depth+1, j)
		}
	case *discordgo.ActionsRow:
		fmt.Fprintf(sb, "%s[%d] ActionsRow (%d children)\n", indent, idx, len(v.Components))
		for j, child := range v.Components {
			formatComponent(sb, child, depth+1, j)
		}
	case *discordgo.MediaGallery:
		fmt.Fprintf(sb, "%s[%d] MediaGallery (%d items)\n", indent, idx, len(v.Items))
		for j, item := range v.Items {
			description := ""
			if item.Description != nil {
				description = *item.Description
			}
			fmt.Fprintf(sb, "%s  [%d] url=%s description=%q\n", indent, j, item.Media.URL, description)
		}
	default:
		fmt.Fprintf(sb, "%s[%d] %T\n", indent, idx, v)
	}
}
