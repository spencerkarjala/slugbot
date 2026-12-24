package image

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	"slugbot/internal/io/slog"
	"slugbot/internal/media"
)

// FluxParams holds parsed arguments for Flux image generation
type FluxParams struct {
	Model         FluxModel
	Fast          bool
	Exact         bool
	Strength      float64
	Width         int
	Height        int
	WidthSet      bool
	HeightSet     bool
	Steps         int
	GuidanceScale float64
	Seed          int64
	Prompt        string
}

var fluxWhitespaceRegex = regexp.MustCompile(`\s+`)
var fluxForwardSlashRegex = regexp.MustCompile(`/`)

// ParseFluxArgs parses command arguments for Flux commands
func ParseFluxArgs(args []string) (*FluxParams, error) {
	return parseFluxArgs(args, FluxSchnell)
}

func parseFluxArgs(args []string, model FluxModel) (*FluxParams, error) {
	params := &FluxParams{
		Model:         model,
		Strength:      0.75,
		Width:         512,
		Height:        512,
		Steps:         4,
		GuidanceScale: 1.0,
		Seed:          -1,
		Prompt:        "",
	}

	if model == FluxSchnell {
		params.GuidanceScale = 3.5 // Legacy Schnell setting; its model ignores guidance.
	}
	i := 0
	prompt := []string{}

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
			params.WidthSet = true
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
			params.HeightSet = true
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
			if model == FluxKlein {
				return nil, fmt.Errorf("Klein uses reference-image editing; --strength is not supported")
			}
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --strength")
			}
			strength, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil || math.IsNaN(strength) || math.IsInf(strength, 0) || strength < 0 || strength > 1 {
				return nil, fmt.Errorf("strength must be between 0 and 1")
			}
			params.Strength = strength
			i += 2

		case "--guidance":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --guidance")
			}
			guidance, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil || math.IsNaN(guidance) || math.IsInf(guidance, 0) {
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
			return nil, fmt.Errorf("these distilled image models do not support --negative")

		default:
			prompt = append(prompt, args[i])
			i++
		}
	}

	params.Prompt = strings.Join(prompt, " ")

	slog.Info("Flux prompt:          ", params.Prompt)
	slog.Info("    width:            ", params.Width)
	slog.Info("    height:           ", params.Height)
	slog.Info("    steps:            ", params.Steps)
	slog.Info("    guidance:         ", params.GuidanceScale)
	slog.Info("    seed:             ", params.Seed)

	if params.Prompt == "" {
		return nil, fmt.Errorf("prompt is empty")
	}
	if model == FluxKlein && params.GuidanceScale != 1.0 {
		return nil, fmt.Errorf("distilled Klein requires --guidance 1")
	}
	if model == FluxKlein && (params.Width%16 != 0 || params.Height%16 != 0) {
		return nil, fmt.Errorf("Klein width and height must be multiples of 16")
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

func fluxUsage(model FluxModel, edit, fast bool) string {
	command, modelName := ".simagine", "FLUX.1 Schnell"
	if edit {
		command = ".sedit"
	}
	guidance := "  --guidance <float> Accepted for compatibility; ignored by Schnell\n"
	if model == FluxKlein {
		command += "2"
		modelName = "FLUX.2 Klein 4B"
		guidance = "  --guidance <float> Must be 1 (default: 1)\n"
	}
	if fast {
		command += "hack"
	}
	result := fmt.Sprintf("Usage: `%s [flags] <prompt>`\nUses %s.\n", command, modelName)
	if fast && edit {
		result += "Experimental editing. Animations can reuse stable regions between frames for speed. Small differences are possible.\n"
	} else if fast {
		result += "Experimental text-to-image generation. CUDA graph replay targets 512×512.\n"
	}
	if edit {
		result += "Reply to an image, GIF, or video, or attach one. GIFs and videos are edited frame by frame.\n"
		if model == FluxKlein {
			result += "Uses reference-image editing.\n"
		}
	}
	sizeDefault := "512"
	if edit {
		sizeDefault = "input image"
	}
	result += fmt.Sprintf("\nFlags:\n  --width <int>      Output width (default: %s)\n  --height <int>     Output height (default: %s)\n", sizeDefault, sizeDefault)
	if fast && edit {
		result += "  --exact            Disable approximate frame reuse\n"
	}
	result += "  --steps <int>      Inference steps (default: 4)\n" + guidance + "  --seed <int>       RNG seed (-1 for random)\n"
	if edit && model == FluxSchnell {
		result += "  --strength <float> Img2img strength 0–1 (default: 0.75)\n"
	}
	return result + "\nAppend :weight to scale the predicted clean latent, e.g. `e :-1.35` (default: 1). Negative weights are supported for abstract effects."
}

// FluxImagineCommand handles text-to-image generation
type FluxImagineCommand struct {
	Model FluxModel
	Fast  bool
	commands.Command
	traits.Promptable
}

func (c *FluxImagineCommand) SetContext(ctx commands.Command) {
	c.Command.SetContext(ctx)
	content := strings.TrimSpace(ctx.Message.Content)
	parts := strings.Split(content, " ")
	if len(parts) > 1 {
		c.Promptable.SetPrompt(strings.Join(parts[1:], " "))
	} else {
		c.Promptable.SetPrompt("")
	}
}

func (c *FluxImagineCommand) Usage() string {
	return fluxUsage(c.Model, false, c.Fast)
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

	content := strings.TrimSpace(c.Message.Content)
	parts := strings.Fields(content)
	for _, arg := range parts[1:] {
		if arg == "--help" || arg == "-h" {
			return c.Reply(c.Usage())
		}
	}
	if len(parts) < 2 {
		return c.Reply(c.Usage())
	}

	params, err := parseFluxArgs(parts[1:], c.Model)
	if err != nil {
		slog.Error("failed to parse flux args: %v", err)
		return err
	}

	timestamp := time.Now().UnixNano()
	outFile := makeFluxFilename(params, timestamp)

	initMsgString := fmt.Sprintf("Generating image for prompt: `%s`...", params.Prompt)
	fp, err := c.StartProgress(initMsgString)
	if err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	progressFile := fp.FilePath

	params.Fast = c.Fast
	request := newFluxWorkerRequest(params, outFile, progressFile, "")
	if err := persistentFluxWorker.run(request, c.ConfirmModelSwitch); err != nil {
		err = fmt.Errorf("error during image generation: %w", err)
		slog.Error(err.Error())

		return err
	}

	return c.ReplyFile("./pyproject/flux/"+outFile, outFile)
}

// FluxEditCommand handles image-to-image editing
type FluxEditCommand struct {
	Model FluxModel
	Fast  bool
	commands.Command
	traits.Promptable
}

func (c *FluxEditCommand) SetContext(ctx commands.Command) {
	c.Command.SetContext(ctx)
	content := strings.TrimSpace(ctx.Message.Content)
	parts := strings.Split(content, " ")
	if len(parts) > 1 {
		c.Promptable.SetPrompt(strings.Join(parts[1:], " "))
	} else {
		c.Promptable.SetPrompt("")
	}
}

func (c *FluxEditCommand) Usage() string {
	return fluxUsage(c.Model, true, c.Fast)
}

func (c *FluxEditCommand) parseArgs(args []string) (*FluxParams, error) {
	exact := c.Fast && slices.Contains(args, "--exact")
	if exact {
		args = slices.DeleteFunc(args, func(arg string) bool { return arg == "--exact" })
	}
	params, err := parseFluxArgs(args, c.Model)
	if err != nil {
		return nil, err
	}
	params.Fast, params.Exact = c.Fast, exact
	return params, nil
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

	content := strings.TrimSpace(c.Message.Content)
	parts := strings.Fields(content)
	for _, arg := range parts[1:] {
		if arg == "--help" || arg == "-h" {
			return c.Reply(c.Usage())
		}
	}
	if len(parts) < 2 {
		return c.Reply(c.Usage())
	}

	params, err := c.parseArgs(parts[1:])
	if err != nil {
		slog.Error("failed to parse flux args: %v", err)
		return err
	}

	input, cleanup, err := media.FindImageEditInput(c.Session, c.Message)
	if err != nil {
		return fmt.Errorf("reply to an image, GIF, or video, or attach one: %w", err)
	}
	defer cleanup()

	timestamp := time.Now().UnixNano()
	outFile := makeFluxFilename(params, timestamp)

	initMsgString := fmt.Sprintf("Editing image with prompt: `%s`...", params.Prompt)
	if input.Kind == media.KindGif || input.Kind == media.KindVideo {
		progress := c.StartFrameProgress(initMsgString)
		defer progress.Stop()
		if err := persistentFluxWorker.editAnimation(input, params, progress.Report, c.ConfirmModelSwitch); err != nil {
			return fmt.Errorf("error editing frames: %w", err)
		}
		return c.ReplyFile(input.Output, strings.TrimSuffix(outFile, ".png")+filepath.Ext(input.Output))
	}

	fp, err := c.StartProgress(initMsgString)
	if err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()
	request := newFluxWorkerRequest(params, outFile, fp.FilePath, input.Path)
	if err := persistentFluxWorker.run(request, c.ConfirmModelSwitch); err != nil {
		err = fmt.Errorf("error during image editing: %w", err)
		slog.Error(err.Error())

		return err
	}

	return c.ReplyFile("./pyproject/flux/"+outFile, outFile)
}
