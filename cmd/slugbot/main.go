package main

import (
	"errors"
	"fmt"
	"os"
	"os/signal"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/commands"
	"slugbot/internal/commands/audio"
	"slugbot/internal/commands/debug"
	"slugbot/internal/commands/image"
	"slugbot/internal/commands/macro"
	"slugbot/internal/commands/video"
	"slugbot/internal/exec"
	"slugbot/internal/io/slog"
	"slugbot/internal/users"
)

// userStore is the process-wide user-record + macro store. Initialized in
// main() before discordgo starts dispatching messages so all handlers see a
// ready store.
var userStore *users.Store

// Create mapping from command strings to factory functions for each command type
var commandHandlers = map[string]func() commands.CommandHandler{
	"arc":            func() commands.CommandHandler { return &image.ArcDistortCommand{} },
	"crop":           func() commands.CommandHandler { return &image.CropCommand{} },
	"resize":         func() commands.CommandHandler { return &image.ResizeCommand{} },
	"magik":          func() commands.CommandHandler { return &image.MagikCommand{} },
	"barrel":         func() commands.CommandHandler { return &image.BarrelDistortCommand{} },
	"ibarrel":        func() commands.CommandHandler { return &image.InverseBarrelDistortCommand{} },
	"polar":          func() commands.CommandHandler { return &image.PolarDistortCommand{} },
	"ipolar":         func() commands.CommandHandler { return &image.InversePolarDistortCommand{} },
	"slide":          func() commands.CommandHandler { return &image.SlideCommand{} },
	"spin":           func() commands.CommandHandler { return &image.SpinCommand{} },
	"frametime":      func() commands.CommandHandler { return &image.FrametimeCommand{} },
	"gif":            func() commands.CommandHandler { return &image.GifCommand{} },
	"concat":         func() commands.CommandHandler { return &image.ConcatCommand{} },
	"download":       func() commands.CommandHandler { return &video.DownloadCommand{} },
	"snip":           func() commands.CommandHandler { return &video.SnipCommand{} },
	".saudio":        func() commands.CommandHandler { return &audio.StableAudioCommand{} },
	".saudio3":       func() commands.CommandHandler { return &audio.StableAudio3Command{} },
	"```saudio":      func() commands.CommandHandler { return &audio.StableAudioWithConfigCommand{} },
	"```toml":        func() commands.CommandHandler { return &audio.StableAudioWithConfigCommand{} },
	".slimit":        func() commands.CommandHandler { return &audio.LimitCommand{} },
	".simagine":      func() commands.CommandHandler { return &image.FluxImagineCommand{} },
	".sedit":         func() commands.CommandHandler { return &image.FluxEditCommand{} },
	".simagine2":     func() commands.CommandHandler { return &image.FluxImagineCommand{Model: image.FluxKlein} },
	".simagine2hack": func() commands.CommandHandler { return &image.FluxImagineCommand{Model: image.FluxKlein, Fast: true} },
	".sedit2":        func() commands.CommandHandler { return &image.FluxEditCommand{Model: image.FluxKlein} },
	".sedit2hack":    func() commands.CommandHandler { return &image.FluxEditCommand{Model: image.FluxKlein, Fast: true} },
	".svideo":        func() commands.CommandHandler { return &video.MiniMaxCommand{} },
	".scodi":         func() commands.CommandHandler { return &audio.CodiCommand{} },
	".scodi2":        func() commands.CommandHandler { return &audio.Codi2Command{} },
	".saudio3test":   func() commands.CommandHandler { return &audio.StableAudio3TestCommand{} },
	".saudio3mod":    func() commands.CommandHandler { return &audio.StableAudio3ModCommand{} },
	".sdebug":        func() commands.CommandHandler { return &debug.InspectCommand{} },
	".smacro":        func() commands.CommandHandler { return &macro.Command{Store: userStore} },
}

const usage = `Usage: .saudio [flags] <prompt words>

  <prompt words>
        collection of all the non-flag strings that make up your prompt

Flags:
  --help, -h, --usage
        display this help message

  --negative
        if present, makes all of the prompt words that follow this flag negative

  --strength int
        how strongly the model follows your prompt
        default: 7 for text2audio, 150 for audio2audio
        note: higher strengths are needed for audio2audio

  --seed int
        RNG seed for generation; default is a random positive integer

  --steps int
        number of diffusion iterations; default: 100
        note: values ≫100 rarely improve results and can hang the bot

  --length int
        length of the audio clip to generate, in seconds; default: 30
        best quality at ~30s; >85s may exhaust GPU VRAM
`

var audioQueue = *exec.NewTaskQueue()
var queueViewOnce sync.Once

func UpdateQueueViewCallback(view *exec.TaskQueueView) {
	if view == nil {
		slog.Error("received nil view in UpdateQueueViewCallback")
		return
	}

	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	for range ticker.C {
		if err := view.Refresh(); err != nil {
			slog.Error("failed to refresh view in channel %s; %v\r\n", view.ChannelID, err)
		}
	}
}

func getCommandList() string {
	var sim, standalone, blocks []string
	for name := range commandHandlers {
		switch {
		case strings.HasPrefix(name, "."):
			standalone = append(standalone, name)
		case strings.HasPrefix(name, "```"):
			// A literal fence would close the Discord help block.
			blocks = append(blocks, strings.TrimPrefix(name, "```")+" code block")
		default:
			sim = append(sim, ".sim "+name)
		}
	}
	slices.Sort(sim)
	slices.Sort(standalone)
	slices.Sort(blocks)
	return "```\n" + strings.Join(slices.Concat(sim, standalone, blocks), "\n") + "\n```"
}

type commandEvents struct {
	mu      sync.Mutex
	pending map[string]func()
}

// Run one revision at a time per source message. While generation is in flight,
// only the newest pending edit needs to run. Other messages proceed independently.
func (e *commandEvents) submit(id string, run func()) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if _, running := e.pending[id]; running {
		e.pending[id] = run
		return
	}
	e.pending[id] = nil
	go func() {
		for {
			run()
			e.mu.Lock()
			run = e.pending[id]
			if run == nil {
				delete(e.pending, id)
				e.mu.Unlock()
				return
			}
			e.pending[id] = nil
			e.mu.Unlock()
		}
	}()
}

func (e *commandEvents) created(s *discordgo.Session, event *discordgo.MessageCreate) {
	if event == nil || event.Message == nil || event.Author == nil || event.Author.Bot || !isCommand(event.Content) {
		return
	}
	// discordgo's state cache updates the original message in place.
	msg := *event.Message
	e.submit(msg.ID, func() { runCommand(s, &msg, false) })
}

func (e *commandEvents) updated(s *discordgo.Session, event *discordgo.MessageUpdate) {
	if event == nil || event.Message == nil || (event.Author != nil && event.Author.Bot) {
		return
	}
	before := event.BeforeUpdate
	changedText := before != nil && event.Content != "" && event.Content != before.Content
	if !changedText && event.EditedTimestamp == nil {
		return
	}
	if !changedText && before != nil && before.EditedTimestamp != nil && !event.EditedTimestamp.After(*before.EditedTimestamp) {
		return
	}
	if event.Content != "" && !isCommand(event.Content) {
		return
	}
	update := *event.Message
	// A complete gateway message already carries the edited command and its inputs.
	// A partial reply can omit the reference even when the cached original has it.
	full := update.Author != nil && !update.Timestamp.IsZero() && update.Attachments != nil &&
		(update.MessageReference != nil || (update.Type != discordgo.MessageTypeReply && (before == nil || before.MessageReference == nil)))
	e.submit(update.ID, func() {
		if full && update.Content != "" {
			runCommand(s, &update, true)
			return
		}
		// Gateway updates can omit the author, input attachments and reply reference.
		msg, err := s.ChannelMessage(update.ChannelID, update.ID)
		if err != nil {
			slog.Warn("could not read edited message ", update.ID, ": ", err)
			return
		}
		if msg.Author == nil || msg.Author.Bot {
			return
		}
		if update.Content != "" {
			// Matching text identifies the revision even if REST and the gateway
			// represent its timestamp at different precision.
			if msg.Content != update.Content {
				if update.EditedTimestamp != nil && msg.EditedTimestamp != nil &&
					msg.EditedTimestamp.Truncate(time.Millisecond).After(update.EditedTimestamp.Truncate(time.Millisecond)) {
					return // REST already has a newer edit.
				}
				msg.Content = update.Content
			}
		} else if msg.EditedTimestamp == nil || !msg.EditedTimestamp.Truncate(time.Millisecond).Equal(update.EditedTimestamp.Truncate(time.Millisecond)) {
			return
		}
		if !isCommand(msg.Content) {
			return
		}
		if msg.GuildID == "" {
			msg.GuildID = update.GuildID
		}
		runCommand(s, msg, true)
	})
}

func runCommand(s *discordgo.Session, msg *discordgo.Message, edited bool) {
	ctx := commands.Command{Session: s, Message: &discordgo.MessageCreate{Message: msg}, Edited: edited}
	if edited {
		if err := ctx.PrepareEdit(); err != nil {
			slog.Warn("could not look up replies to ", msg.ID, ": ", err)
			return
		}
		slog.Info("processing edited command ", msg.ID)
	}
	if err := dispatchCommand(ctx); err != nil {
		ctx.HandleError(err)
	}
}

func normalizeCommand(content string) string {
	rest, ok := strings.CutPrefix(strings.TrimLeftFunc(content, unicode.IsSpace), ".")
	if !ok {
		return content
	}
	if trimmed := strings.TrimLeftFunc(rest, unicode.IsSpace); len(trimmed) != len(rest) {
		return "." + trimmed
	}
	return content
}

// .sim subcommands share the registry with standalone command prefixes.
func isCommand(content string) bool {
	parts := strings.Fields(normalizeCommand(content))
	if len(parts) == 0 {
		return false
	}
	prefix := parts[0]
	_, audio3 := audio.StableAudio3Prefixes[prefix]
	_, registered := commandHandlers[prefix]
	return audio3 || prefix == ".sim" || prefix == ".saudiosm" ||
		(registered && (strings.HasPrefix(prefix, ".") || strings.HasPrefix(prefix, "```")))
}

func dispatchCommand(ctx commands.Command) error {
	message := ctx.Message
	message.Content = normalizeCommand(message.Content)
	parts := strings.Fields(message.Content)
	prefix := parts[0]
	if userStore != nil {
		if err := userStore.Touch(message.Author.ID); err != nil {
			slog.Warn("user store touch failed: ", err)
		}
		if prefix != ".smacro" {
			message.Content = users.ExpandMacros(message.Content, userStore.Macros(message.Author.ID))
			parts = strings.Fields(message.Content)
		}
	}

	name := prefix
	audio3, isAudio3 := audio.StableAudio3Prefixes[prefix]
	switch {
	case prefix == ".sim":
		if len(parts) < 2 || parts[1] == "help" {
			return ctx.Reply(getCommandList())
		}
		name = parts[1]
	case prefix == ".saudiosm":
		name = ".saudio"
	case isAudio3:
		name = ".saudio3"
	}
	newCommand, ok := commandHandlers[name]
	if !ok {
		return ctx.Reply(getCommandList())
	}
	command := newCommand()
	command.SetContext(ctx)

	switch prefix {
	case ".sim", ".sdebug", ".smacro", ".slimit":
		if err := command.Apply(); err != nil {
			command.HandleError(err)
		}
		return nil
	}
	help := slices.Contains(parts, "--help") || slices.Contains(parts, "-h") || slices.Contains(parts, "--usage")
	if isAudio3 && help {
		return ctx.Reply("```\n" + audio.StableAudio3Help + "\n```")
	}
	if sa3, ok := command.(*audio.StableAudio3Command); ok {
		sa3.Size, sa3.Domain = audio3.Size, audio3.Domain
		sa3.SetPrompt(strings.Join(parts[1:], " "))
	}
	// TOML commands validate and normalize their input in Apply.
	if _, config := command.(*audio.StableAudioWithConfigCommand); !config {
		if err := command.Validate(); err != nil {
			if prefix == ".saudio3mod" {
				return err
			}
			return errors.New(command.Usage())
		}
	}
	switch c := command.(type) {
	case *audio.StableAudioCommand:
		c.SetPrompt(strings.Join(append(parts[1:], "--small"), " "))
		if help {
			return ctx.Reply("```\n" + usage + "\n```")
		}
	case *audio.StableAudio3ModCommand:
		if len(parts) < 2 || !slices.Contains([]string{"r", "rand", "random"}, parts[1]) || c.RandomHelpRequested() {
			return c.Apply()
		}
	}

	task, ok := command.(exec.Task)
	if !ok {
		return fmt.Errorf("command %s cannot be queued", name)
	}
	queueViewOnce.Do(func() {
		go UpdateQueueViewCallback(exec.NewTaskQueueView(&audioQueue, ctx.Session, message.ChannelID))
	})
	<-audioQueue.Enqueue(task)
	return nil
}

// func loadDiscordToken() (string, error) {
// 	token, ok := os.LookupEnv("DISCORD_API_KEY")
// 	if !ok || token == "" {
// 		return "", fmt.Errorf("environment variable DISCORD_API_KEY is not set")
// 	}
// 	return token, nil
// }

func loadDiscordToken() (string, error) {
	return os.Getenv("DISCORD_API_KEY"), nil
	// token, err := keyring.Get("slugbot-production", "token")
	//
	//	if err == keyring.ErrNotFound {
	//		fmt.Print("Enter your Discord API token:")
	//		input, _ := bufio.NewReader(os.Stdin).ReadString('\n')
	//		input = strings.TrimSpace(input)
	//		if err := keyring.Set("slugbot-production", "token", input); err != nil {
	//			return "", fmt.Errorf("couldn't save token: %w", err)
	//		}
	//		return input, nil
	//	} else if err != nil {
	//
	//		return "", fmt.Errorf("couldn't retrieve token: %w", err)
	//	}
	//
	// return token, nil
}

func main() {
	//token, err := loadDiscordToken()
	token := os.Getenv("DISCORD_API_KEY")
	//if err != nil {
	// slog.Error("error loading Discord token, ", err)
	// }
	slog.SetLevel(slog.LevelTrace)

	store, err := users.LoadStore("data/users.json")
	if err != nil {
		slog.Error("error loading user store: ", err)
		return
	}
	userStore = store

	dg, err := discordgo.New("Bot " + token)
	if err != nil {
		slog.Error("error creating Discord session,", err)
		return
	}
	dg.Client.Timeout = 5 * time.Minute

	dg.Identify.Intents |= discordgo.IntentsMessageContent
	// Keep recent edit timestamps for filtering repeated and embed-only updates.
	dg.State.MaxMessageCount = 32
	// Register work in gateway order. Each handler returns before doing I/O.
	dg.SyncEvents = true
	events := &commandEvents{pending: make(map[string]func())}
	dg.AddHandler(events.created)
	dg.AddHandler(events.updated)

	err = dg.Open()
	if err != nil {
		slog.Error("error opening connection,", err)
		return
	}

	fmt.Println("Bot is now running. Press CTRL-C to exit.")
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	<-stop

	if err := exec.Models.Shutdown(); err != nil {
		slog.Warn("error stopping model worker: ", err)
	}
	dg.Close()
}
