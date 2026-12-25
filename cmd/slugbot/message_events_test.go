package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"slugbot/internal/commands"
	"slugbot/internal/commands/audio"
	"slugbot/internal/commands/image"
	"slugbot/internal/helpers"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func discordResponse(body string) *http.Response {
	return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
}

func TestCommandPrefixes(t *testing.T) {
	prefixes := []string{".sim", ".saudiosm"}
	for name := range commandHandlers {
		if strings.HasPrefix(name, ".") {
			prefixes = append(prefixes, name)
		}
	}
	for name := range audio.StableAudio3Prefixes {
		prefixes = append(prefixes, name)
	}
	const args = "  first.  second\n. sim --seed 42  "
	for _, prefix := range prefixes {
		for _, gap := range []string{"", " ", "  \t", "\u00a0"} {
			input := "." + gap + prefix[1:] + args
			require.True(t, isCommand(input), input)
			require.Equal(t, prefix+args, normalizeCommand(input))
		}
	}
	for _, input := range []string{"", ".", ".   ", ". unknown", ". .sim", "text. sim", ". crop"} {
		require.False(t, isCommand(input), input)
	}
	block := "```toml\nprompt = \". sim\"\n```"
	require.Equal(t, block, normalizeCommand(block))
}

func TestCommandPrefixOnCreateAndEdit(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.State.User = &discordgo.User{ID: "bot"}
	var replies []string
	s.Client.Transport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method == http.MethodGet {
			return discordResponse("[]"), nil
		}
		var reply discordgo.MessageSend
		if err := json.NewDecoder(r.Body).Decode(&reply); err != nil {
			return nil, err
		}
		replies = append(replies, reply.Content)
		return discordResponse(`{"id":"reply"}`), nil
	})
	events := &commandEvents{pending: make(map[string]func())}
	msg := &discordgo.Message{
		ID: "1", ChannelID: "2", Author: &discordgo.User{ID: "3"},
		Timestamp: time.Now(), Attachments: []*discordgo.MessageAttachment{}, Content: ". saudio --help",
	}
	events.created(s, &discordgo.MessageCreate{Message: msg})
	waitForCommands(t, events)
	require.Equal(t, ". saudio --help", msg.Content)
	for _, input := range []string{". simagine --help", ".  sa3fx --help", "  . sim frametime --help"} {
		edit := *msg
		edit.Content = input
		events.updated(s, &discordgo.MessageUpdate{Message: &edit, BeforeUpdate: msg})
		waitForCommands(t, events)
		require.Equal(t, input, edit.Content)
	}
	require.Equal(t, []string{
		"```\n" + usage + "\n```", commandHandlers[".simagine"]().Usage(),
		"```\n" + audio.StableAudio3Help + "\n```", commandHandlers["frametime"]().Usage(),
	}, replies)
}

func TestCommandListReply(t *testing.T) {
	session, err := discordgo.New("Bot test")
	require.NoError(t, err)
	var reply discordgo.Message
	session.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		require.NoError(t, json.NewDecoder(req.Body).Decode(&reply))
		return discordResponse(`{"id":"reply"}`), nil
	})
	for _, input := range []string{".sim help", ".sim", ".sim unknown"} {
		msg := &discordgo.Message{ID: "1", ChannelID: "2", Author: &discordgo.User{ID: "3"}, Content: input}
		reply.Content = ""
		require.NoError(t, dispatchCommand(commands.Command{Session: session, Message: &discordgo.MessageCreate{Message: msg}}))
		require.True(t, strings.HasPrefix(reply.Content, "```\n.sim arc\n.sim barrel\n.sim concat\n.sim crop\n"))
		require.True(t, strings.HasSuffix(reply.Content, "\nsaudio code block\ntoml code block\n```"))
		lines := strings.Split(reply.Content, "\n")
		require.Len(t, lines, len(commandHandlers)+2)
		split := slices.Index(lines, ".saudio")
		require.Greater(t, split, 1)
		require.True(t, slices.IsSorted(lines[1:split]))
		require.True(t, slices.IsSorted(lines[split:len(lines)-3]))
		for name := range commandHandlers {
			switch {
			case strings.HasPrefix(name, "."):
				require.Contains(t, lines[split:], name)
			case !strings.HasPrefix(name, "```"):
				require.Contains(t, lines[1:split], ".sim "+name)
			}
		}
		for _, alias := range []string{".sa3", ".sa3fx", ".sa3m", ".saudio3fx", ".saudio3m", ".saudiosm"} {
			require.NotContains(t, lines, alias)
			require.True(t, isCommand(alias), alias)
		}
	}
}

func TestVideoHelpWithoutMedia(t *testing.T) {
	session, err := discordgo.New("Bot test")
	require.NoError(t, err)
	var reply discordgo.Message
	session.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		assert.Equal(t, http.MethodPost, req.Method)
		assert.NoError(t, json.NewDecoder(req.Body).Decode(&reply))
		return discordResponse(`{"id":"reply"}`), nil
	})
	msg := &discordgo.Message{ID: "1", ChannelID: "2", Author: &discordgo.User{ID: "3"}, Content: ".svideo --help"}
	require.True(t, isCommand(msg.Content))
	require.NoError(t, dispatchCommand(commands.Command{Session: session, Message: &discordgo.MessageCreate{Message: msg}}))
	require.Contains(t, reply.Content, "MiniMax H3")
	require.Contains(t, reply.Content, ".svideo [flags] <prompt>")
}

func TestFrametimeHelpWithoutMedia(t *testing.T) {
	session, err := discordgo.New("Bot test")
	require.NoError(t, err)
	var replies []string
	session.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		require.Equal(t, http.MethodPost, req.Method)
		var reply discordgo.Message
		require.NoError(t, json.NewDecoder(req.Body).Decode(&reply))
		replies = append(replies, reply.Content)
		return discordResponse(`{"id":"reply"}`), nil
	})
	for _, args := range []string{"-help", "--help", "50 -help"} {
		msg := &discordgo.Message{ID: "1", ChannelID: "2", Author: &discordgo.User{ID: "3"}, Content: ".sim frametime " + args}
		require.NoError(t, dispatchCommand(commands.Command{Session: session, Message: &discordgo.MessageCreate{Message: msg}}))
	}
	usage := commandHandlers["frametime"]().Usage()
	require.Contains(t, usage, "milliseconds")
	require.Equal(t, []string{usage, usage, usage}, replies)
}

func checkEditingStatus(t *testing.T, req *http.Request) {
	t.Helper()
	assert.Equal(t, http.MethodPatch, req.Method)
	var payload map[string]json.RawMessage
	if assert.NoError(t, json.NewDecoder(req.Body).Decode(&payload)) {
		assert.JSONEq(t, `"Editing..."`, string(payload["content"]))
		assert.NotContains(t, payload, "attachments", "keep the existing upload visible")
	}
}

func waitForCommands(t *testing.T, events *commandEvents) {
	t.Helper()
	require.Eventually(t, func() bool {
		events.mu.Lock()
		defer events.mu.Unlock()
		return len(events.pending) == 0
	}, 3*time.Second, time.Millisecond)
}

// Stand in for generation while exercising command dispatch, queueing and upload.
type testFluxEdit struct {
	image.FluxEditCommand
	generate func(*testFluxEdit) error
}

func (c *testFluxEdit) Apply() error { return c.generate(c) }

func TestEditedGenerationReplacesOriginalUpload(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.State.User = &discordgo.User{ID: "bot", Bot: true}
	events := &commandEvents{pending: make(map[string]func())}
	source := &discordgo.Message{
		ID: "100", ChannelID: "channel", GuildID: "guild", Author: &discordgo.User{ID: "user"},
		Content: ".sedit2 red", MessageReference: &discordgo.MessageReference{MessageID: "90"},
	}
	edited := time.Now().UTC()
	latest := *source
	latest.Content = ".sedit2 blue"
	latest.EditedTimestamp = &edited
	latest.GuildID = "" // REST may omit gateway-only context.
	latest.Attachments = []*discordgo.MessageAttachment{{Filename: "source.png"}}

	started, release := make(chan struct{}), make(chan struct{})
	var prompts []string
	var editing bool
	original := commandHandlers[".sedit2"]
	t.Cleanup(func() { commandHandlers[".sedit2"] = original })
	commandHandlers[".sedit2"] = func() commands.CommandHandler {
		return &testFluxEdit{generate: func(c *testFluxEdit) error {
			prompts = append(prompts, c.Message.Content)
			if len(prompts) == 1 {
				close(started)
				<-release
			} else {
				assert.True(t, editing, "show the status before the new generation starts")
				assert.Equal(t, "guild", c.Message.GuildID)
				assert.Equal(t, "90", c.Message.MessageReference.MessageID)
				assert.Equal(t, "source.png", c.Message.Attachments[0].Filename)
			}
			return c.ReplyAttachment("", "result.png", strings.NewReader(c.Message.Content))
		}}
	}

	var requests, uploads []string
	s.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		path := strings.Split(req.URL.Path, "/channels/channel/")[1]
		requests = append(requests, req.Method+" "+path)
		switch req.Method {
		case "GET":
			if path == "messages/100" {
				body, err := json.Marshal(latest)
				return discordResponse(string(body)), err
			}
			assert.Equal(t, "after=100&limit=10", req.URL.RawQuery)
			return discordResponse(`[{"id":"105","type":19,"author":{"id":"bot"},"message_reference":{"message_id":"100"}}]`), nil
		case "POST", "PATCH":
			if req.Header.Get("Content-Type") == "application/json" {
				checkEditingStatus(t, req)
				editing = true
				return discordResponse(`{"id":"105"}`), nil
			}
			if err := req.ParseMultipartForm(1024); err != nil {
				return nil, err
			}
			f, header, err := req.FormFile("files[0]")
			if err != nil {
				return nil, err
			}
			defer f.Close()
			data, err := io.ReadAll(f)
			uploads = append(uploads, string(data))
			assert.Equal(t, "result.png", header.Filename)
			var payload struct {
				Attachments []struct{ ID, Filename string }
				Reference   *discordgo.MessageReference `json:"message_reference"`
			}
			if err := json.Unmarshal([]byte(req.FormValue("payload_json")), &payload); err != nil {
				return nil, err
			}
			if req.Method == "POST" {
				assert.Equal(t, "100", payload.Reference.MessageID)
			} else if assert.Len(t, payload.Attachments, 1) {
				assert.Equal(t, "0", payload.Attachments[0].ID)
				assert.Equal(t, "result.png", payload.Attachments[0].Filename)
			}
			return discordResponse(`{"id":"105"}`), err
		}
		return nil, fmt.Errorf("unexpected request %s", req.Method)
	})

	events.created(s, &discordgo.MessageCreate{Message: source})
	select {
	case <-started:
	case <-time.After(3 * time.Second):
		t.Fatal("first generation did not start")
	}
	// Two rapid partial events while the original upload is still pending.
	for _, rev := range []time.Time{edited.Add(-time.Second), edited} {
		events.updated(s, &discordgo.MessageUpdate{Message: &discordgo.Message{
			ID: source.ID, ChannelID: source.ChannelID, GuildID: source.GuildID, EditedTimestamp: &rev,
		}})
	}
	close(release)
	waitForCommands(t, events)
	assert.Equal(t, []string{".sedit2 red", ".sedit2 blue"}, prompts)
	assert.Equal(t, prompts, uploads)
	assert.Equal(t, []string{"POST messages", "GET messages/100", "GET messages", "PATCH messages/105", "PATCH messages/105"}, requests)
}

func TestEditedCommandReplyWindow(t *testing.T) {
	for _, tc := range []struct {
		name               string
		priorReplyPosition int
		want               []string
	}{
		{"ordinary message edited into command", 0, []string{"POST messages"}},
		{"tenth subsequent message", 10, []string{"PATCH messages/110 Editing...", "PATCH messages/110"}},
		{"eleventh subsequent message", 11, []string{"POST messages"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, err := discordgo.New("Bot test")
			require.NoError(t, err)
			s.State.User = &discordgo.User{ID: "bot"}
			events := &commandEvents{pending: make(map[string]func())}
			edited := time.Now().UTC()
			source := &discordgo.Message{
				ID: "100", ChannelID: "channel", Author: &discordgo.User{ID: "user"},
				Content: ".sedit2 --help", EditedTimestamp: &edited,
			}
			var history []discordgo.Message
			for i := 1; i <= 30; i++ {
				m := discordgo.Message{ID: strconv.Itoa(100 + i), Author: s.State.User, Type: discordgo.MessageTypeReply,
					MessageReference: &discordgo.MessageReference{MessageID: "other"}}
				if i == 1 {
					m.Author = &discordgo.User{ID: "another-bot", Bot: true}
					m.MessageReference.MessageID = source.ID
				}
				if i == tc.priorReplyPosition {
					m.MessageReference.MessageID = source.ID
				}
				history = append(history, m)
			}
			var writes []string
			s.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				path := strings.Split(req.URL.Path, "/channels/channel/")[1]
				if req.Method == "GET" {
					var value any = source
					if path == "messages" {
						assert.Equal(t, "after=100&limit=10", req.URL.RawQuery)
						page := slices.Clone(history[:10])
						slices.Reverse(page)
						value = page
					}
					body, err := json.Marshal(value)
					return discordResponse(string(body)), err
				}
				var payload struct {
					Content     string
					Attachments []discordgo.MessageAttachment
				}
				err := json.NewDecoder(req.Body).Decode(&payload)
				if payload.Content == "Editing..." {
					assert.Nil(t, payload.Attachments)
					writes = append(writes, req.Method+" "+path+" Editing...")
					return discordResponse(`{"id":"110"}`), err
				}
				writes = append(writes, req.Method+" "+path)
				assert.Contains(t, payload.Content, "Usage: `.sedit2")
				if req.Method == "PATCH" {
					assert.NotNil(t, payload.Attachments)
					assert.Empty(t, payload.Attachments)
				}
				return discordResponse(`{"id":"110"}`), err
			})
			events.updated(s, &discordgo.MessageUpdate{Message: source})
			waitForCommands(t, events)
			assert.Equal(t, tc.want, writes)
		})
	}
}

func TestIgnoreNonCommandUpdates(t *testing.T) {
	e := &commandEvents{pending: make(map[string]func())}
	edited := time.Now().UTC()
	for _, event := range []*discordgo.MessageUpdate{
		{Message: &discordgo.Message{Content: ".sedit2 prompt"}}, // embed update
		{Message: &discordgo.Message{Content: ".sedit2 prompt", Author: &discordgo.User{Bot: true}, EditedTimestamp: &edited}},
		{Message: &discordgo.Message{Content: "ordinary text", EditedTimestamp: &edited}},
		{Message: &discordgo.Message{Content: ".sedit2 prompt", EditedTimestamp: &edited}, BeforeUpdate: &discordgo.Message{Content: ".sedit2 prompt", EditedTimestamp: &edited}},
	} {
		e.updated(nil, event)
	}
	require.Empty(t, e.pending)
}

func TestFailedEditedCommandReplacesStatusAndKeepsAttachment(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	s.State.User = &discordgo.User{ID: "bot"}
	var contents []string
	s.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.Method == "GET" {
			return discordResponse(`[{"id":"105","type":19,"author":{"id":"bot"},"message_reference":{"message_id":"100"},"attachments":[{"id":"888","filename":"old.png"}]}]`), nil
		}
		assert.Equal(t, http.MethodPatch, req.Method)
		assert.True(t, strings.HasSuffix(req.URL.Path, "/messages/105"))
		var edit discordgo.MessageEdit
		if err := json.NewDecoder(req.Body).Decode(&edit); err != nil {
			return nil, err
		}
		if assert.NotNil(t, edit.Content) {
			contents = append(contents, *edit.Content)
		}
		assert.Nil(t, edit.Attachments)
		return discordResponse(`{"id":"105"}`), nil
	})
	runCommand(s, &discordgo.Message{
		ID: "100", ChannelID: "channel", Author: &discordgo.User{ID: "user"},
		Content: ".sedit2 chrome --strength 0.5",
	}, true)
	assert.Equal(t, []string{"Editing...", "Error occurred while processing: Klein uses reference-image editing; --strength is not supported"}, contents)
}

func TestImageEditUsesOriginalInput(t *testing.T) {
	s, err := discordgo.New("Bot test")
	require.NoError(t, err)
	msg := &discordgo.MessageCreate{Message: &discordgo.Message{
		ID: "100", ChannelID: "channel", Author: &discordgo.User{ID: "user"},
	}}
	s.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		assert.Equal(t, "before=100&limit=50", req.URL.RawQuery)
		return discordResponse(`[{"id":"99","attachments":[{"content_type":"image/png","url":"previous.png"}]}]`), nil
	})
	input, err := helpers.GetImageReference(s, msg)
	require.NoError(t, err)
	require.Equal(t, "previous.png", input)

	msg.Attachments = []*discordgo.MessageAttachment{{ContentType: "image/png", URL: "attached.png"}}
	input, err = helpers.GetImageReference(s, msg)
	require.NoError(t, err)
	require.Equal(t, "attached.png", input)
}

func TestCorrectingKleinStrengthReplacesErrorWithImage(t *testing.T) {
	const corrected = ".sedit2 chrome is made of chrome --steps 8"
	const errorText = "Error occurred while processing: Klein uses reference-image editing; --strength is not supported"
	for _, tc := range []struct {
		name string
		full bool
		text string
	}{
		{"changed content without edit timestamp", true, corrected},
		{"partial event with rounded timestamp", false, corrected},
		{"timestamp-only event with rounded timestamp", false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, err := discordgo.New("Bot test")
			require.NoError(t, err)
			s.State.User = &discordgo.User{ID: "bot", Bot: true}
			e := &commandEvents{pending: make(map[string]func())}
			revision := time.Date(2026, 11, 23, 6, 32, 45, 123456000, time.UTC)
			original := &discordgo.Message{
				ID: "100", ChannelID: "channel", Author: &discordgo.User{ID: "user"},
				Timestamp: revision.Add(-time.Minute), Content: corrected + " --strength 0.5",
				Attachments: []*discordgo.MessageAttachment{{Filename: "input.png"}},
			}
			latest := *original
			latest.Content, latest.EditedTimestamp = corrected, &revision
			var calls []string
			s.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				path := strings.TrimPrefix(req.URL.Path, "/api/v9/channels/channel/")
				calls = append(calls, req.Method+" "+path)
				switch {
				case req.Method == "POST" && path == "messages":
					var out discordgo.MessageSend
					if err := json.NewDecoder(req.Body).Decode(&out); err != nil {
						return nil, err
					}
					assert.Equal(t, errorText, out.Content)
					assert.Equal(t, "100", out.Reference.MessageID)
				case req.Method == "GET" && path == "messages/100":
					body, err := json.Marshal(latest)
					return discordResponse(string(body)), err
				case req.Method == "GET" && path == "messages":
					assert.Equal(t, "after=100&limit=10", req.URL.RawQuery)
					return discordResponse(`[{"id":"101","type":19,"author":{"id":"bot"},"message_reference":{"message_id":"100"}}]`), nil
				case req.Method == "PATCH" && path == "messages/101":
					if req.Header.Get("Content-Type") == "application/json" {
						checkEditingStatus(t, req)
						return discordResponse(`{"id":"101"}`), nil
					}
					if err := req.ParseMultipartForm(4096); err != nil {
						return nil, err
					}
					var out struct{ Content *string }
					if err := json.Unmarshal([]byte(req.FormValue("payload_json")), &out); err != nil {
						return nil, err
					}
					if assert.NotNil(t, out.Content) {
						assert.Empty(t, *out.Content)
					}
					f, header, err := req.FormFile("files[0]")
					if err != nil {
						return nil, err
					}
					f.Close()
					assert.Equal(t, "corrected.png", header.Filename)
				default:
					return nil, fmt.Errorf("unexpected Discord request %s %s", req.Method, req.URL)
				}
				return discordResponse(`{"id":"101"}`), nil
			})
			// Exercise the real Klein parser and error reply for the invalid prompt.
			e.created(s, &discordgo.MessageCreate{Message: original})
			waitForCommands(t, e)
			require.Equal(t, []string{"POST messages"}, calls)

			factory := commandHandlers[".sedit2"]
			t.Cleanup(func() { commandHandlers[".sedit2"] = factory })
			commandHandlers[".sedit2"] = func() commands.CommandHandler {
				return &testFluxEdit{generate: func(c *testFluxEdit) error {
					assert.Equal(t, corrected, c.Message.Content)
					return c.ReplyAttachment("", "corrected.png", strings.NewReader("replacement image"))
				}}
			}
			wire := latest
			wire.EditedTimestamp = nil
			want := []string{"POST messages"}
			if !tc.full {
				rounded := revision.Truncate(time.Millisecond)
				wire = discordgo.Message{ID: original.ID, ChannelID: original.ChannelID, Content: tc.text, EditedTimestamp: &rounded}
				want = append(want, "GET messages/100")
			}
			e.updated(s, &discordgo.MessageUpdate{Message: &wire, BeforeUpdate: original})
			waitForCommands(t, e)
			assert.Equal(t, append(want, "GET messages", "PATCH messages/101", "PATCH messages/101"), calls)
		})
	}
}

func TestEditedGenerationWritesOnlyOneReply(t *testing.T) {
	for _, tc := range []struct {
		name       string
		history    string
		firstWrite string
	}{
		{"existing reply", `[{"id":"105","type":19,"author":{"id":"bot"},"message_reference":{"message_id":"100"}}]`, "PATCH messages/105"},
		{"no prior reply", "[]", "POST messages"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, err := discordgo.New("Bot test")
			require.NoError(t, err)
			s.State.User = &discordgo.User{ID: "bot", Bot: true}
			var writes []string
			s.Client.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
				path := strings.TrimPrefix(req.URL.Path, "/api/v9/channels/channel/")
				if req.Method == "GET" {
					assert.Equal(t, "messages", path)
					assert.Equal(t, "after=100&limit=10", req.URL.RawQuery)
					return discordResponse(tc.history), nil
				}
				if req.Header.Get("Content-Type") == "application/json" {
					assert.Equal(t, "PATCH messages/105", tc.firstWrite)
					assert.Equal(t, "messages/105", path)
					checkEditingStatus(t, req)
					return discordResponse(`{"id":"105"}`), nil
				}
				writes = append(writes, req.Method+" "+path)
				if err := req.ParseMultipartForm(4096); err != nil {
					return nil, err
				}
				var payload struct {
					Content     *string
					Attachments []discordgo.MessageAttachment
				}
				if err := json.Unmarshal([]byte(req.FormValue("payload_json")), &payload); err != nil {
					return nil, err
				}
				if len(writes) == 1 {
					if assert.NotNil(t, payload.Content) {
						assert.Equal(t, "first result", *payload.Content)
					}
				} else {
					assert.Nil(t, payload.Content, "keep the first result's caption")
					var ids []string
					for _, att := range payload.Attachments {
						ids = append(ids, att.ID)
					}
					assert.Equal(t, []string{"888", "0"}, ids)
				}
				return discordResponse(`{"id":"105","attachments":[{"id":"888","filename":"first.png"}]}`), nil
			})
			c := commands.Command{
				Session: s, Edited: true,
				Message: &discordgo.MessageCreate{Message: &discordgo.Message{ChannelID: "channel", ID: "100"}},
			}
			require.NoError(t, c.PrepareEdit())
			progress, err := c.StartProgress("generating")
			require.NoError(t, err)
			require.Empty(t, progress.FilePath)
			require.NoError(t, progress.Update("halfway"))
			require.NoError(t, c.ReplyAttachment("first result", "first.png", strings.NewReader("one")))
			require.Equal(t, []string{tc.firstWrite}, writes)
			require.NoError(t, c.ReplyAttachment("", "second.png", strings.NewReader("two")))
			require.NoError(t, progress.Stop())
			require.Equal(t, []string{tc.firstWrite, "PATCH messages/105"}, writes)
		})
	}
}
