package main

import (
	"fmt"
	"os"
	"os/signal"
	"slices"
	"strings"
	"time"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/commands"
	"slugbot/internal/commands/audio"
	"slugbot/internal/commands/debug"
	"slugbot/internal/commands/image"
	"slugbot/internal/commands/macro"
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
	"arc":          func() commands.CommandHandler { return &image.ArcDistortCommand{} },
	"crop":         func() commands.CommandHandler { return &image.CropCommand{} },
	"barrel":       func() commands.CommandHandler { return &image.BarrelDistortCommand{} },
	"ibarrel":      func() commands.CommandHandler { return &image.InverseBarrelDistortCommand{} },
	"polar":        func() commands.CommandHandler { return &image.PolarDistortCommand{} },
	"ipolar":       func() commands.CommandHandler { return &image.InversePolarDistortCommand{} },
	"slide":        func() commands.CommandHandler { return &image.SlideCommand{} },
	"spin":         func() commands.CommandHandler { return &image.SpinCommand{} },
	"frametime":    func() commands.CommandHandler { return &image.FrametimeCommand{} },
	".saudio":      func() commands.CommandHandler { return &audio.StableAudioCommand{} },
	".saudio3":     func() commands.CommandHandler { return &audio.StableAudio3Command{} },
	"```saudio":    func() commands.CommandHandler { return &audio.StableAudioWithConfigCommand{} },
	"```toml":      func() commands.CommandHandler { return &audio.StableAudioWithConfigCommand{} },
	".slimit":      func() commands.CommandHandler { return &audio.LimitCommand{} },
	".simagine":    func() commands.CommandHandler { return &image.FluxImagineCommand{} },
	".sedit":       func() commands.CommandHandler { return &image.FluxEditCommand{} },
	".scodi":       func() commands.CommandHandler { return &audio.CodiCommand{} },
	".scodi2":      func() commands.CommandHandler { return &audio.Codi2Command{} },
	".saudio3test": func() commands.CommandHandler { return &audio.StableAudio3TestCommand{} },
	".sdebug":      func() commands.CommandHandler { return &debug.InspectCommand{} },
	".smacro":      func() commands.CommandHandler { return &macro.Command{Store: userStore} },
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
var audioQueueView *exec.TaskQueueView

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
	var keys []string
	for key := range commandHandlers {
		keys = append(keys, "`"+key+"`")
	}
	return strings.Join(keys, ", ")
}

func messageCreateHandler(session *discordgo.Session, message *discordgo.MessageCreate) {
	if message == nil || message.Author == nil || message.Author.Bot {
		return
	}

	content := strings.TrimSpace(message.Content)
	if len(content) < 1 {
		return
	}

	parts := strings.Fields(message.Content)

	_, isStableAudio3 := audio.StableAudio3Prefixes[parts[0]]
	if !isStableAudio3 &&
		parts[0] != ".sim" && parts[0] != ".saudio" && parts[0] != ".saudiosm" && parts[0] != ".slimit" && parts[0] != "```saudio" && parts[0] != "```toml" && parts[0] != ".simagine" && parts[0] != ".sedit" && parts[0] != ".scodi" && parts[0] != ".scodi2" && parts[0] != ".saudio3test" && parts[0] != ".sdebug" && parts[0] != ".smacro" {
		return
	}

	if parts[0] == ".imagine" {
		return
	}

	// At this point we know the message is a recognized bot command. Record
	// the interaction and expand any !macro tokens before downstream parsing.
	if userStore != nil {
		if err := userStore.Touch(message.Author.ID); err != nil {
			slog.Warn("user store touch failed: ", err)
		}
		// .smacro itself shouldn't be macro-expanded — the user is defining
		// or referencing tags by name and expansion would mangle that.
		if parts[0] != ".smacro" {
			if macros := userStore.Macros(message.Author.ID); len(macros) > 0 {
				expanded := users.ExpandMacros(message.Content, macros)
				if expanded != message.Content {
					message.Content = expanded
					parts = strings.Fields(expanded)
				}
			}
		}
	}

	if parts[0] == ".saudio" || parts[0] == ".saudiosm" {
		commandConstructor, ok := commandHandlers[".saudio"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occured while processing .saudio prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		// need to validate input before we can save the prompt
		if err := command.Validate(); err != nil {
			session.ChannelMessageSend(message.ChannelID, command.Usage())
			slog.Error("couldn't validate Stable Audio command: %v", err)
			return
		}

		// command should be an audio-generation command, so leave if it's not Promptable
		stableAudioCommand, ok := command.(*audio.StableAudioCommand)
		if !ok {
			slog.Fatal("somehow created a non-Stable-Audio command from .saudio prompt")
			return
		}

		// finally, set the prompt
		parts = append(parts, "--small")
		stableAudioCommand.SetPrompt(strings.Join(parts[1:], " "))

		if slices.Contains(parts, "--help") || slices.Contains(parts, "-h") || slices.Contains(parts, "--usage") {
			session.ChannelMessageSend(message.ChannelID, "```\n"+usage+"\n```")
			return
		}

		if audioQueueView == nil {
			audioQueueView := *exec.NewTaskQueueView(&audioQueue, session, message.ChannelID)
			go UpdateQueueViewCallback(&audioQueueView)
		}

		audioQueue.Enqueue(stableAudioCommand)
		return
	}

	if prefixInfo, ok := audio.StableAudio3Prefixes[parts[0]]; ok {
		if slices.Contains(parts, "--help") || slices.Contains(parts, "-h") || slices.Contains(parts, "--usage") {
			session.ChannelMessageSend(message.ChannelID, "```\n"+audio.StableAudio3Help+"\n```")
			return
		}

		commandConstructor, ok := commandHandlers[".saudio3"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing "+parts[0]+" prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		sa3Command, ok := command.(*audio.StableAudio3Command)
		if !ok {
			slog.Fatal("somehow created a non-Stable-Audio-3 command from Stable Audio 3 prompt")
			return
		}
		sa3Command.Size = prefixInfo.Size
		sa3Command.Domain = prefixInfo.Domain

		if err := command.Validate(); err != nil {
			session.ChannelMessageSend(message.ChannelID, command.Usage())
			slog.Error("couldn't validate Stable Audio 3 command: %v", err)
			return
		}

		sa3Command.SetPrompt(strings.Join(parts[1:], " "))

		if audioQueueView == nil {
			audioQueueView := *exec.NewTaskQueueView(&audioQueue, session, message.ChannelID)
			go UpdateQueueViewCallback(&audioQueueView)
		}

		audioQueue.Enqueue(sa3Command)
		return
	}

	if parts[0] == "```saudio" || parts[0] == "```toml" {
		commandConstructor, ok := commandHandlers["```saudio"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occured while processing .saudio prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		if audioQueueView == nil {
			audioQueueView := *exec.NewTaskQueueView(&audioQueue, session, message.ChannelID)
			go UpdateQueueViewCallback(&audioQueueView)
		}

		stableAudioCommand, ok := command.(*audio.StableAudioWithConfigCommand)
		if !ok {
			slog.Fatal("somehow created a non-Stable-Audio command from ```saudio prompt")
			return
		}

		audioQueue.Enqueue(stableAudioCommand)
		return
	}

	if parts[0] == ".slimit" {
		commandConstructor, ok := commandHandlers[".slimit"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing .slimit prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		slimitCommand, ok := command.(*audio.LimitCommand)
		if !ok || slimitCommand == nil {
			slog.Fatal("somehow created a non-limit command from .slimit prompt")
			return
		}

		slog.Info("applying .slimit command...")
		slimitCommand.Apply()
		return
	}

	if parts[0] == ".simagine" {
		commandConstructor, ok := commandHandlers[".simagine"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing .simagine prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		if err := command.Validate(); err != nil {
			session.ChannelMessageSend(message.ChannelID, command.Usage())
			slog.Error("couldn't validate Flux imagine command: %v", err)
			return
		}

		fluxCommand, ok := command.(*image.FluxImagineCommand)
		if !ok {
			slog.Fatal("somehow created a non-Flux command from .simagine prompt")
			return
		}

		if audioQueueView == nil {
			audioQueueView := *exec.NewTaskQueueView(&audioQueue, session, message.ChannelID)
			go UpdateQueueViewCallback(&audioQueueView)
		}

		audioQueue.Enqueue(fluxCommand)
		return
	}

	if parts[0] == ".sdebug" {
		commandConstructor, ok := commandHandlers[".sdebug"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing .sdebug")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)
		if err := command.Apply(); err != nil {
			session.ChannelMessageSend(message.ChannelID, "Error: "+err.Error())
		}
		return
	}

	if parts[0] == ".smacro" {
		commandConstructor, ok := commandHandlers[".smacro"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing .smacro")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)
		if err := command.Apply(); err != nil {
			session.ChannelMessageSend(message.ChannelID, "Error: "+err.Error())
		}
		return
	}

	if parts[0] == ".scodi" {
		commandConstructor, ok := commandHandlers[".scodi"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing .scodi prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		if err := command.Validate(); err != nil {
			session.ChannelMessageSend(message.ChannelID, command.Usage())
			slog.Error("couldn't validate Codi command: %v", err)
			return
		}

		codiCommand, ok := command.(*audio.CodiCommand)
		if !ok {
			slog.Fatal("somehow created a non-Codi command from .scodi prompt")
			return
		}

		if audioQueueView == nil {
			audioQueueView := *exec.NewTaskQueueView(&audioQueue, session, message.ChannelID)
			go UpdateQueueViewCallback(&audioQueueView)
		}

		audioQueue.Enqueue(codiCommand)
		return
	}

	if parts[0] == ".scodi2" {
		commandConstructor, ok := commandHandlers[".scodi2"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing .scodi2 prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		if err := command.Validate(); err != nil {
			session.ChannelMessageSend(message.ChannelID, command.Usage())
			slog.Error("couldn't validate Codi2 command: %v", err)
			return
		}

		codi2Command, ok := command.(*audio.Codi2Command)
		if !ok {
			slog.Fatal("somehow created a non-Codi2 command from .scodi2 prompt")
			return
		}

		if audioQueueView == nil {
			audioQueueView := *exec.NewTaskQueueView(&audioQueue, session, message.ChannelID)
			go UpdateQueueViewCallback(&audioQueueView)
		}

		audioQueue.Enqueue(codi2Command)
		return
	}

	if parts[0] == ".saudio3test" {
		commandConstructor, ok := commandHandlers[".saudio3test"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing .saudio3test prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		if err := command.Validate(); err != nil {
			session.ChannelMessageSend(message.ChannelID, command.Usage())
			slog.Error("couldn't validate saudio3test command: %v", err)
			return
		}

		saudio3testCommand, ok := command.(*audio.StableAudio3TestCommand)
		if !ok {
			slog.Fatal("somehow created a non-saudio3test command from .saudio3test prompt")
			return
		}

		if audioQueueView == nil {
			audioQueueView := *exec.NewTaskQueueView(&audioQueue, session, message.ChannelID)
			go UpdateQueueViewCallback(&audioQueueView)
		}

		audioQueue.Enqueue(saudio3testCommand)
		return
	}

	if parts[0] == ".sedit" {
		commandConstructor, ok := commandHandlers[".sedit"]
		if !ok {
			session.ChannelMessageSend(message.ChannelID, "Error occurred while processing .sedit prompt")
			return
		}
		command := commandConstructor()
		command.SetContext(session, message)

		if err := command.Validate(); err != nil {
			session.ChannelMessageSend(message.ChannelID, command.Usage())
			slog.Error("couldn't validate Flux edit command: %v", err)
			return
		}

		fluxCommand, ok := command.(*image.FluxEditCommand)
		if !ok {
			slog.Fatal("somehow created a non-Flux command from .sedit prompt")
			return
		}

		if audioQueueView == nil {
			audioQueueView := *exec.NewTaskQueueView(&audioQueue, session, message.ChannelID)
			go UpdateQueueViewCallback(&audioQueueView)
		}

		audioQueue.Enqueue(fluxCommand)
		return
	}

	if len(parts) < 2 {
		session.ChannelMessageSend(message.ChannelID, "Usage: .sim <word>")
		return
	}

	commandString := parts[1]
	commandConstructor, ok := commandHandlers[commandString]
	if !ok {
		session.ChannelMessageSend(message.ChannelID, "Received unknown command '`"+commandString+"`'; must be one of '"+getCommandList()+"'")
		return
	}

	command := commandConstructor()
	command.SetContext(session, message)
	if err := command.Apply(); err != nil {
		session.ChannelMessageSend(message.ChannelID, "Error occurred while processing: "+err.Error())
	}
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

	dg.AddHandler(messageCreateHandler)

	err = dg.Open()
	if err != nil {
		slog.Error("error opening connection,", err)
		return
	}

	fmt.Println("Bot is now running. Press CTRL-C to exit.")
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt)
	<-stop

	dg.Close()
}
