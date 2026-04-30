package image

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	"slugbot/internal/discord"
	"slugbot/internal/helpers"
	"slugbot/internal/io/slog"

	"github.com/bwmarrin/discordgo"
)

// FluxParams holds parsed arguments for Flux image generation
type FluxParams struct {
	Width          int
	Height         int
	Steps          int
	Strength       float64
	GuidanceScale  float64
	Seed           int64
	Prompt         string
	NegativePrompt string
}

var fluxWhitespaceRegex = regexp.MustCompile(`\s+`)
var fluxForwardSlashRegex = regexp.MustCompile(`/`)

// ParseFluxArgs parses command arguments for Flux commands
func ParseFluxArgs(args []string) (*FluxParams, error) {
	params := &FluxParams{
		Width:          512,
		Height:         512,
		Steps:          4,
		Strength:       0.75,
		GuidanceScale:  0.0,
		Seed:           -1,
		Prompt:         "",
		NegativePrompt: "",
	}

	i := 0
	prompt := []string{}
	negativePrompt := []string{}
	collectNegative := false

	for i < len(args) {
		switch args[i] {
		case "--width":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --width")
			}
			width, err := strconv.Atoi(args[i+1])
			if err != nil || width <= 0 {
				return nil, fmt.Errorf("invalid width: %v", args[i+1])
			}
			params.Width = width
			i += 2

		case "--height":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --height")
			}
			height, err := strconv.Atoi(args[i+1])
			if err != nil || height <= 0 {
				return nil, fmt.Errorf("invalid height: %v", args[i+1])
			}
			params.Height = height
			i += 2

		case "--steps":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --steps")
			}
			steps, err := strconv.Atoi(args[i+1])
			if err != nil || steps <= 0 {
				return nil, fmt.Errorf("invalid steps: %v", args[i+1])
			}
			params.Steps = steps
			i += 2

		case "--strength":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --strength")
			}
			strength, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil {
				return nil, fmt.Errorf("invalid strength: %v", args[i+1])
			}
			params.Strength = strength
			i += 2

		case "--guidance":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --guidance")
			}
			guidance, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil {
				return nil, fmt.Errorf("invalid guidance: %v", args[i+1])
			}
			params.GuidanceScale = guidance
			i += 2

		case "--seed":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --seed")
			}
			seed, err := strconv.ParseInt(args[i+1], 10, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid seed: %v", args[i+1])
			}
			params.Seed = seed
			i += 2

		case "--negative":
			collectNegative = true
			i++

		default:
			if !collectNegative {
				prompt = append(prompt, args[i])
			} else {
				negativePrompt = append(negativePrompt, args[i])
			}
			i++
		}
	}

	params.Prompt = strings.Join(prompt, " ")
	params.NegativePrompt = strings.Join(negativePrompt, " ")

	slog.Info("Flux prompt:          ", params.Prompt)
	slog.Info("Flux negative prompt: ", params.NegativePrompt)
	slog.Info("    width:            ", params.Width)
	slog.Info("    height:           ", params.Height)
	slog.Info("    steps:            ", params.Steps)
	slog.Info("    strength:         ", params.Strength)
	slog.Info("    guidance:         ", params.GuidanceScale)
	slog.Info("    seed:             ", params.Seed)

	if params.Prompt == "" {
		return nil, fmt.Errorf("prompt is empty")
	}

	return params, nil
}

func fluxTruncate(s string, max int) string {
	r := []rune(s)
	if len(r) > max {
		return string(r[:max])
	}
	return s
}

func makeFluxFilename(params *FluxParams, timestamp int64) string {
	baseString := fluxTruncate(params.Prompt, 100)
	baseString = fluxWhitespaceRegex.ReplaceAllString(baseString, "-")
	baseString = fluxForwardSlashRegex.ReplaceAllString(baseString, "")
	return fmt.Sprintf("flux-%s-%d.png", baseString, timestamp)
}

// FluxImagineCommand handles text-to-image generation
type FluxImagineCommand struct {
	commands.Command
	traits.Promptable
}

func (c *FluxImagineCommand) SetContext(s *discordgo.Session, m *discordgo.MessageCreate) {
	c.Command.SetContext(s, m)
	content := strings.TrimSpace(m.Content)
	parts := strings.Split(content, " ")
	if len(parts) > 1 {
		c.Promptable.SetPrompt(strings.Join(parts[1:], " "))
	} else {
		c.Promptable.SetPrompt("")
	}
}

func (c *FluxImagineCommand) Usage() string {
	return "Usage: `.simagine [flags] <prompt>`\n\nFlags:\n  --width <int>      Output width (default: 512)\n  --height <int>     Output height (default: 512)\n  --steps <int>      Inference steps (default: 4)\n  --guidance <float> CFG scale (default: 0.0)\n  --seed <int>       RNG seed (-1 for random)\n  --negative         Words after this are negative prompt"
}

func (c *FluxImagineCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}

	args := strings.Fields(c.Message.Content)
	if len(args) < 2 {
		return errors.New(c.Usage())
	}

	return nil
}

func (c *FluxImagineCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	triggeringMessage := &discordgo.MessageReference{
		MessageID: c.Message.ID,
		ChannelID: c.Message.ChannelID,
	}

	content := strings.TrimSpace(c.Message.Content)
	parts := strings.Fields(content)
	for _, arg := range parts[1:] {
		if arg == "--help" || arg == "-h" {
			c.Session.ChannelMessageSendReply(c.Message.ChannelID, c.Usage(), triggeringMessage)
			return nil
		}
	}
	if len(parts) < 2 {
		c.Session.ChannelMessageSendReply(c.Message.ChannelID, c.Usage(), triggeringMessage)
		return nil
	}

	params, err := ParseFluxArgs(parts[1:])
	if err != nil {
		slog.Error("failed to parse flux args: %v", err)
		return err
	}

	timestamp := time.Now().Unix()
	outFile := makeFluxFilename(params, timestamp)

	fp, err := discord.NewFilePollMessage(
		discord.ConcreteSession{Session: c.Session},
		c.Message.ChannelID,
		triggeringMessage.MessageID,
		1*time.Second,
	)
	if err != nil {
		return fmt.Errorf("failed to init progress poller: %w", err)
	}

	initMsgString := fmt.Sprintf("Generating image for prompt: `%s`...", params.Prompt)
	if err := fp.Start(initMsgString); err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	progressFile := fp.FilePath

	cmdArgs := []string{
		"run",
		"generate.py",
		"--prompt", params.Prompt,
		"--output", outFile,
		"--progress_file", progressFile,
		"--width", fmt.Sprintf("%d", params.Width),
		"--height", fmt.Sprintf("%d", params.Height),
		"--steps", fmt.Sprintf("%d", params.Steps),
		"--guidance_scale", fmt.Sprintf("%0.2f", params.GuidanceScale),
		"--seed", fmt.Sprintf("%d", params.Seed),
	}

	command := exec.Command("uv", cmdArgs...)
	command.Stdout = os.Stdout
	command.Stderr = os.Stderr
	command.Dir = "./pyproject/flux"
	// Don't set command.Env - exec.Command inherits parent environment by default

	if err := command.Run(); err != nil {
		err = fmt.Errorf("error during image generation: %w", err)
		slog.Error(err.Error())

		errorMessage, createMessageErr := discord.NewMessage(discord.ConcreteSession{Session: c.Session}, c.Message.ChannelID)
		if createMessageErr != nil {
			err = fmt.Errorf("%w; when creating a new discord message, another error occurred: %w", err, createMessageErr)
			return err
		}

		if sendMessageErr := errorMessage.Create(err.Error()); sendMessageErr != nil {
			err = fmt.Errorf("%w; when sending the error message to discord, another error occurred: %w", err, sendMessageErr)
		}

		return err
	}

	file, err := os.Open("./pyproject/flux/" + outFile)
	if err != nil {
		c.Session.ChannelMessageSendReply(c.Message.ChannelID, "Failed to open output file: "+err.Error(), triggeringMessage)
		return err
	}
	defer file.Close()

	finalMessage := &discordgo.MessageSend{
		Files: []*discordgo.File{{
			Name:   outFile,
			Reader: file,
		}},
		Reference: triggeringMessage,
	}

	if _, err := c.Session.ChannelMessageSendComplex(c.Message.ChannelID, finalMessage); err != nil {
		c.Session.ChannelMessageSend(c.Message.ChannelID, "Failed to send file: "+err.Error())
		return err
	}

	return nil
}

// FluxEditCommand handles image-to-image editing
type FluxEditCommand struct {
	commands.Command
	traits.Promptable
}

func (c *FluxEditCommand) SetContext(s *discordgo.Session, m *discordgo.MessageCreate) {
	c.Command.SetContext(s, m)
	content := strings.TrimSpace(m.Content)
	parts := strings.Split(content, " ")
	if len(parts) > 1 {
		c.Promptable.SetPrompt(strings.Join(parts[1:], " "))
	} else {
		c.Promptable.SetPrompt("")
	}
}

func (c *FluxEditCommand) Usage() string {
	return "Usage: `.sedit [flags] <prompt>` (reply to image or attach image)\n\nFlags:\n  --width <int>      Output width (default: 512)\n  --height <int>     Output height (default: 512)\n  --steps <int>      Inference steps (default: 4)\n  --strength <float> Img2img strength (default: 0.75)\n  --guidance <float> CFG scale (default: 0.0)\n  --seed <int>       RNG seed (-1 for random)\n  --negative         Words after this are negative prompt"
}

func (c *FluxEditCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}

	args := strings.Fields(c.Message.Content)
	if len(args) < 2 {
		return errors.New(c.Usage())
	}

	return nil
}

func (c *FluxEditCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	triggeringMessage := &discordgo.MessageReference{
		MessageID: c.Message.ID,
		ChannelID: c.Message.ChannelID,
	}

	content := strings.TrimSpace(c.Message.Content)
	parts := strings.Fields(content)
	for _, arg := range parts[1:] {
		if arg == "--help" || arg == "-h" {
			c.Session.ChannelMessageSendReply(c.Message.ChannelID, c.Usage(), triggeringMessage)
			return nil
		}
	}
	if len(parts) < 2 {
		c.Session.ChannelMessageSendReply(c.Message.ChannelID, c.Usage(), triggeringMessage)
		return nil
	}

	params, err := ParseFluxArgs(parts[1:])
	if err != nil {
		slog.Error("failed to parse flux args: %v", err)
		return err
	}

	// Get input image using the helper function
	imageURL, err := helpers.GetImageReference(c.Session, c.Message)
	if err != nil {
		c.Session.ChannelMessageSendReply(c.Message.ChannelID, "Could not find an image. Reply to a message with an image or attach one.", triggeringMessage)
		return fmt.Errorf("failed to get image reference: %w", err)
	}

	slog.Info("Found image URL: ", imageURL)

	// Download the image to a temp file
	initImagePath, err := helpers.DownloadImage(imageURL)
	if err != nil {
		c.Session.ChannelMessageSendReply(c.Message.ChannelID, "Failed to download input image: "+err.Error(), triggeringMessage)
		return fmt.Errorf("failed to download input image: %w", err)
	}
	defer os.Remove(initImagePath)

	slog.Info("Downloaded input image to: ", initImagePath)

	timestamp := time.Now().Unix()
	outFile := makeFluxFilename(params, timestamp)

	fp, err := discord.NewFilePollMessage(
		discord.ConcreteSession{Session: c.Session},
		c.Message.ChannelID,
		triggeringMessage.MessageID,
		1*time.Second,
	)
	if err != nil {
		return fmt.Errorf("failed to init progress poller: %w", err)
	}

	initMsgString := fmt.Sprintf("Editing image with prompt: `%s`...", params.Prompt)
	if err := fp.Start(initMsgString); err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	progressFile := fp.FilePath

	cmdArgs := []string{
		"run",
		"generate.py",
		"--prompt", params.Prompt,
		"--output", outFile,
		"--progress_file", progressFile,
		"--init_image", initImagePath,
		"--strength", fmt.Sprintf("%0.2f", params.Strength),
		"--width", fmt.Sprintf("%d", params.Width),
		"--height", fmt.Sprintf("%d", params.Height),
		"--steps", fmt.Sprintf("%d", params.Steps),
		"--guidance_scale", fmt.Sprintf("%0.2f", params.GuidanceScale),
		"--seed", fmt.Sprintf("%d", params.Seed),
	}

	command := exec.Command("uv", cmdArgs...)
	command.Stdout = os.Stdout
	command.Stderr = os.Stderr
	command.Dir = "./pyproject/flux"
	// Don't set command.Env - exec.Command inherits parent environment by default

	if err := command.Run(); err != nil {
		err = fmt.Errorf("error during image editing: %w", err)
		slog.Error(err.Error())

		errorMessage, createMessageErr := discord.NewMessage(discord.ConcreteSession{Session: c.Session}, c.Message.ChannelID)
		if createMessageErr != nil {
			err = fmt.Errorf("%w; when creating a new discord message, another error occurred: %w", err, createMessageErr)
			return err
		}

		if sendMessageErr := errorMessage.Create(err.Error()); sendMessageErr != nil {
			err = fmt.Errorf("%w; when sending the error message to discord, another error occurred: %w", err, sendMessageErr)
		}

		return err
	}

	file, err := os.Open("./pyproject/flux/" + outFile)
	if err != nil {
		c.Session.ChannelMessageSendReply(c.Message.ChannelID, "Failed to open output file: "+err.Error(), triggeringMessage)
		return err
	}
	defer file.Close()

	finalMessage := &discordgo.MessageSend{
		Files: []*discordgo.File{{
			Name:   outFile,
			Reader: file,
		}},
		Reference: triggeringMessage,
	}

	if _, err := c.Session.ChannelMessageSendComplex(c.Message.ChannelID, finalMessage); err != nil {
		c.Session.ChannelMessageSend(c.Message.ChannelID, "Failed to send file: "+err.Error())
		return err
	}

	return nil
}
