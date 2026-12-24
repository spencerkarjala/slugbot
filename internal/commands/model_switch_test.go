package commands

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

type switchTransport func(*http.Request) (*http.Response, error)

func (f switchTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func switchResponse(body string) *http.Response {
	return &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
}

func switchCommand(t *testing.T) *Command {
	t.Helper()
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.State.User = &discordgo.User{ID: "bot", Bot: true}
	require.NotZero(t, s.Identify.Intents&discordgo.IntentGuildMessageReactions)
	require.NotZero(t, s.Identify.Intents&discordgo.IntentDirectMessageReactions)
	return &Command{Session: s, Message: &discordgo.MessageCreate{Message: &discordgo.Message{
		ID: "source", ChannelID: "channel", Author: &discordgo.User{ID: "owner"},
	}}}
}

func TestModelSwitchDecision(t *testing.T) {
	for _, tc := range []struct {
		name, answer, removed string
	}{
		{"confirm", "✅", "❌"},
		{"cancel", "❌", "✅"},
		{"timeout", "", "✅"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := switchCommand(t)
			c.Edited = true
			progress, err := c.StartProgress("generating")
			require.NoError(t, err)
			var handler func(*discordgo.Session, *discordgo.MessageReactionAdd)
			add := func(h any) func() {
				handler = h.(func(*discordgo.Session, *discordgo.MessageReactionAdd))
				return func() { handler = nil }
			}
			react := func(user, channel, message, emoji string) {
				handler(c.Session, &discordgo.MessageReactionAdd{MessageReaction: &discordgo.MessageReaction{
					UserID: user, ChannelID: channel, MessageID: message, Emoji: discordgo.Emoji{Name: emoji},
				}})
			}
			var calls []string
			c.Session.Client.Transport = switchTransport(func(r *http.Request) (*http.Response, error) {
				path := strings.Split(r.URL.Path, "/channels/channel/")[1]
				calls = append(calls, r.Method+" "+path)
				switch r.Method {
				case "POST":
					var reply discordgo.MessageSend
					require.NoError(t, json.NewDecoder(r.Body).Decode(&reply))
					require.Equal(t, "source", reply.Reference.MessageID)
					require.Contains(t, reply.Content, "This will switch models, are you sure?")
					require.Contains(t, reply.Content, "10 seconds")
				case "PUT":
					require.NotNil(t, handler)
					for _, emoji := range []string{"✅", "❌"} {
						react("bot", "channel", "prompt", emoji)
						react("other", "channel", "prompt", emoji)
						react("owner", "channel", "source", emoji)
						react("owner", "elsewhere", "prompt", emoji)
					}
					react("owner", "channel", "prompt", "👍")
					if tc.answer != "" && strings.Contains(path, tc.answer) {
						react("owner", "channel", "prompt", tc.answer)
						react("owner", "channel", "prompt", tc.removed)
					}
				}
				return switchResponse(`{"id":"prompt"}`), nil
			})
			timeout := time.Second
			if tc.answer == "" {
				timeout = 500 * time.Millisecond
			}
			start := time.Now()
			err = c.confirmModelSwitch(timeout, add)
			if tc.answer == "" {
				require.GreaterOrEqual(t, time.Since(start), timeout)
			}
			if tc.answer == "✅" {
				require.NoError(t, err)
			} else {
				require.ErrorIs(t, err, errSwitchCanceled)
				c.HandleError(fmt.Errorf("wrapped: %w", err))
			}
			require.Nil(t, handler)
			want := []string{
				"POST messages", "PUT messages/prompt/reactions/✅/@me", "PUT messages/prompt/reactions/❌/@me",
				"DELETE messages/prompt/reactions/" + tc.removed + "/@me",
			}
			require.Equal(t, want, calls, "keep the decision visible during generation")
			require.NoError(t, progress.Stop())
			require.NoError(t, progress.Stop())
			if tc.answer == "✅" {
				want = append(want, "DELETE messages/prompt")
			}
			require.Equal(t, want, calls)
		})
	}
}

func TestConfirmedPromptLivesUntilBatchFinishes(t *testing.T) {
	c := switchCommand(t)
	var deleted []string
	c.Session.Client.Transport = switchTransport(func(r *http.Request) (*http.Response, error) {
		switch r.Method {
		case "GET":
			return switchResponse(`{"id":"source","channel_id":"channel"}`), nil
		case "POST":
			var msg discordgo.MessageSend
			require.NoError(t, json.NewDecoder(r.Body).Decode(&msg))
			return switchResponse(fmt.Sprintf(`{"id":%q}`, msg.Content)), nil
		case "DELETE":
			deleted = append(deleted, strings.Split(r.URL.Path, "/channels/channel/messages/")[1])
		}
		return switchResponse("{}"), nil
	})
	progress, err := c.StartProgress("progress")
	require.NoError(t, err)
	c.confirmedPrompts = append(c.confirmedPrompts, "prompt")
	require.NoError(t, c.Reply("first"))
	require.NoError(t, c.Reply("second"))
	require.Empty(t, deleted)
	require.NoError(t, progress.Stop())
	require.ElementsMatch(t, []string{"progress", "prompt"}, deleted)
}

func TestCanceledEditRestoresCaptionAndSkipsConfirmation(t *testing.T) {
	c := switchCommand(t)
	c.Edited = true
	var edits []string
	c.Session.Client.Transport = switchTransport(func(r *http.Request) (*http.Response, error) {
		if r.Method == "GET" {
			return switchResponse(fmt.Sprintf(`[
				{"id":"result","author":{"id":"bot"},"type":19,"message_reference":{"message_id":"source"},"content":"caption"},
				{"id":"prompt","author":{"id":"bot"},"type":19,"message_reference":{"message_id":"source"},"content":%q}
			]`, switchPrompt)), nil
		}
		require.Equal(t, "PATCH", r.Method)
		require.True(t, strings.HasSuffix(r.URL.Path, "/messages/result"))
		var edit discordgo.MessageEdit
		require.NoError(t, json.NewDecoder(r.Body).Decode(&edit))
		require.Nil(t, edit.Attachments)
		edits = append(edits, *edit.Content)
		return switchResponse(`{"id":"result"}`), nil
	})
	require.NoError(t, c.PrepareEdit())
	c.HandleError(errSwitchCanceled)
	require.Equal(t, []string{"Editing...", "caption"}, edits)
}

func TestReactionSetupFailureDropsSwitch(t *testing.T) {
	c := switchCommand(t)
	var removed, deleted bool
	c.Session.Client.Transport = switchTransport(func(r *http.Request) (*http.Response, error) {
		switch r.Method {
		case "POST":
			return switchResponse(`{"id":"prompt"}`), nil
		case "PUT":
			return nil, fmt.Errorf("reaction unavailable")
		case "DELETE":
			deleted = strings.HasSuffix(r.URL.Path, "/messages/prompt")
		}
		return switchResponse("{}"), nil
	})
	err := c.confirmModelSwitch(time.Second, func(any) func() {
		return func() { removed = true }
	})
	require.ErrorContains(t, err, "reaction unavailable")
	require.True(t, removed)
	require.True(t, deleted)
}
