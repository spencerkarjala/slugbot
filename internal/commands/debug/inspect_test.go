package debug

import (
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func TestInspectForward(t *testing.T) {
	msg := &discordgo.Message{ID: "forward", MessageSnapshots: []discordgo.MessageSnapshot{
		{Message: &discordgo.Message{Content: "a cat", Attachments: []*discordgo.MessageAttachment{{Filename: "cat.png"}}}},
	}}
	body := formatMessage(msg)
	require.Contains(t, body, "Message id=forward")
	require.Contains(t, body, "Forwarded message [0]")
	require.Contains(t, body, "a cat")
	require.Contains(t, body, "Attachments (1)")
	require.Contains(t, body, "filename=cat.png")
}
