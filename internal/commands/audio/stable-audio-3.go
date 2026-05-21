package audio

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
	"slugbot/internal/io/slog"

	"github.com/bwmarrin/discordgo"
)

// StableAudio3Variant is a resolved upstream model name passed to generate.py.
type StableAudio3Variant string

const (
	StableAudio3SmallMusic     StableAudio3Variant = "small-music"
	StableAudio3SmallMusicBase StableAudio3Variant = "small-music-base"
	StableAudio3SmallSFX       StableAudio3Variant = "small-sfx"
	StableAudio3SmallSFXBase   StableAudio3Variant = "small-sfx-base"
	StableAudio3Medium         StableAudio3Variant = "medium"
	StableAudio3MediumBase     StableAudio3Variant = "medium-base"
)

// StableAudio3PrefixInfo carries the size + domain encoded by each Discord prefix.
// The remaining flag-level choice (base vs tuned) is parsed from the message body.
type StableAudio3PrefixInfo struct {
	Size   string // "small" | "medium"
	Domain string // "music" | "fx" | "" (medium is single-domain)
}

// StableAudio3Prefixes routes Discord command prefixes to their size + domain.
var StableAudio3Prefixes = map[string]StableAudio3PrefixInfo{
	".saudio3":   {Size: "medium", Domain: ""},
	".sa3":       {Size: "medium", Domain: ""},
	".saudio3m":  {Size: "small", Domain: "music"},
	".sa3m":      {Size: "small", Domain: "music"},
	".saudio3fx": {Size: "small", Domain: "fx"},
	".sa3fx":     {Size: "small", Domain: "fx"},
}

// StableAudio3Help is the long-form help shown when --help/-h/--usage is passed.
const StableAudio3Help = `Stable Audio 3 — six upstream models routed by prefix + --base:

  .saudio3   / .sa3      → medium             (not yet supported)
   └── --base            → medium-base        (not yet supported)

  .saudio3m  / .sa3m     → small-music        (tuned)
   └── --base            → small-music-base

  .saudio3fx / .sa3fx    → small-sfx          (tuned)
   └── --base            → small-sfx-base

Flags:
  -b  --base                use the un-post-trained base variant
  -r  --raw                 skip the auto-prepended "TrackType: Music, " / "TrackType: SFX, "
  -c  --strength N          cfg_scale; default 1.0 (tuned) or 7.0 (base)
  -a  --apg N               apg_scale; default 1.0 (full APG); 0.0 = vanilla CFG. Sane range [0,1]; outside is extrapolation
  -l  --length S            clip length in seconds (default 30)
  -s  --steps N             diffusion steps; default 8 (tuned) or 50 (base)
  -S  --seed N              fixed RNG seed (default random)
  -m  --sampler NAME        one of pingpong (default), euler, dpmpp, rk4
  -n  --negative <words>    everything after this flag becomes the negative prompt

By default .saudio3m prepends "TrackType: Music, " and .saudio3fx prepends
"TrackType: SFX, " to match the post-training distribution. Pass --raw to disable.

Examples:
  .saudio3fx sneezing dog                  → small-sfx (tuned)
  .saudio3m lo-fi hip hop                  → small-music (tuned)
  .saudio3m --base dream pop synth         → small-music-base (cfg 7.0)
  .saudio3fx --length 15 --seed 42 glass   → small-sfx, 15s, seed 42`

type StableAudio3Command struct {
	commands.Command
	traits.Promptable
	Size   string // set by the dispatcher from the message prefix
	Domain string // set by the dispatcher from the message prefix
}

type StableAudio3Params struct {
	Length         float64
	Strength       float64
	APG            float64
	Prompt         string
	NegativePrompt string
	Seed           int64
	Steps          int64
	Sampler        string
	Base           bool
	Raw            bool
	Variant        StableAudio3Variant
	StrengthSet    bool
	StepsSet       bool
}

// validStableAudio3Samplers lists the sampler_type values supported by SA3's
// rectified-flow models (rf_denoiser objective).
var validStableAudio3Samplers = map[string]bool{
	"pingpong": true,
	"euler":    true,
	"dpmpp":    true,
	"rk4":      true,
}

// stableAudio3FilenameUnsafeRegex strips characters that torchaudio's ffmpeg backend
// interprets as URL-spec protocol/query markers when writing FLAC output.
var stableAudio3FilenameUnsafeRegex = regexp.MustCompile(`[:?]`)

// resolveStableAudio3Variant maps (size, domain, base) to the upstream model name.
// Returns an error for combinations that don't exist in the upstream registry or
// that aren't currently runnable on this hardware.
func resolveStableAudio3Variant(size, domain string, base bool) (StableAudio3Variant, error) {
	if size == "medium" {
		// Medium isn't split by domain in the upstream registry, and it's currently
		// unrunnable on this hardware.
		return "", fmt.Errorf("the medium variant is not currently supported (insufficient VRAM); use `.saudio3m` / `.saudio3fx` for the small variants")
	}
	if size != "small" {
		return "", fmt.Errorf("invalid size %q (must be 'small' or 'medium')", size)
	}
	switch domain {
	case "music":
		if base {
			return StableAudio3SmallMusicBase, nil
		}
		return StableAudio3SmallMusic, nil
	case "fx":
		if base {
			return StableAudio3SmallSFXBase, nil
		}
		return StableAudio3SmallSFX, nil
	}
	return "", fmt.Errorf("invalid domain %q (must be 'music' or 'fx')", domain)
}

func (c *StableAudio3Command) SetContext(s *discordgo.Session, m *discordgo.MessageCreate) {
	c.Command.SetContext(s, m)
	content := strings.TrimSpace(m.Content)
	parts := strings.Split(content, " ")
	if len(parts) > 1 {
		c.Promptable.SetPrompt(strings.Join(parts[1:], " "))
	} else {
		c.Promptable.SetPrompt("")
	}
}

func (c *StableAudio3Command) Usage() string {
	return "Usage: `.saudio3m <prompt>` (music) / `.saudio3fx <prompt>` (fx); add `--base` for the un-post-trained variant. `.saudio3` runs medium (not yet supported). See `--help` for details."
}

func (c *StableAudio3Command) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}
	if len(strings.Fields(c.Message.Content)) < 2 {
		return errors.New(c.Usage())
	}
	return nil
}

func ParseStableAudio3Args(args []string, size, domain string) (*StableAudio3Params, error) {
	params := &StableAudio3Params{
		Length:  30.0,
		APG:     1.0,
		Seed:    -1,
		Sampler: "pingpong",
	}

	i := 0
	var prompt, negativePrompt []string
	collectNegative := false
	for i < len(args) {
		switch args[i] {
		case "--length", "-l":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --length")
			}
			v, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil || v <= 0.0 {
				return nil, fmt.Errorf("invalid length: %v", args[i+1])
			}
			params.Length = v
			i += 2

		case "--strength", "-c":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --strength")
			}
			v, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil {
				return nil, fmt.Errorf("invalid strength: %v", args[i+1])
			}
			params.Strength = v
			params.StrengthSet = true
			i += 2

		case "--apg", "-a":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --apg")
			}
			v, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil {
				return nil, fmt.Errorf("invalid apg: %v", args[i+1])
			}
			params.APG = v
			i += 2

		case "--seed", "-S":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --seed")
			}
			v, err := strconv.ParseInt(args[i+1], 10, 64)
			if err != nil || v < 0 {
				return nil, fmt.Errorf("invalid seed '%s' (needs to be a positive integer): %w", args[i+1], err)
			}
			params.Seed = v
			i += 2

		case "--steps", "-s":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --steps")
			}
			v, err := strconv.ParseInt(args[i+1], 10, 64)
			if err != nil || v < 0 {
				return nil, fmt.Errorf("invalid steps '%s' (needs to be >0): %w", args[i+1], err)
			}
			params.Steps = v
			params.StepsSet = true
			i += 2

		case "--base", "-b":
			params.Base = true
			i++

		case "--raw", "-r":
			params.Raw = true
			i++

		case "--sampler", "-m":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --sampler")
			}
			s := args[i+1]
			if !validStableAudio3Samplers[s] {
				return nil, fmt.Errorf("invalid --sampler %q (must be one of pingpong, euler, dpmpp, rk4)", s)
			}
			params.Sampler = s
			i += 2

		case "--negative", "-n":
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

	variant, err := resolveStableAudio3Variant(size, domain, params.Base)
	if err != nil {
		return nil, err
	}
	params.Variant = variant

	// Base variants want cfg_scale=7.0; post-trained variants want 1.0. Honor an
	// explicit --strength if given, otherwise pick the right default for the variant.
	if !params.StrengthSet {
		if params.Base {
			params.Strength = 7.0
		} else {
			params.Strength = 1.0
		}
	}

	// Post-trained variants are step-distilled (8 steps); base variants are not
	// and want ~50 per the upstream docs. Same auto-flip pattern as --strength.
	if !params.StepsSet {
		if params.Base {
			params.Steps = 50
		} else {
			params.Steps = 8
		}
	}

	params.Prompt = strings.Join(prompt, " ")
	params.NegativePrompt = strings.Join(negativePrompt, " ")

	if params.Prompt == "" {
		return nil, fmt.Errorf("prompt is empty")
	}

	// The post-trained small variants were fine-tuned with a "TrackType: {Music,SFX}, "
	// prefix; prepending it matches the training distribution and gives much better
	// results than a bare prompt. --raw opts out for users who want full control.
	if !params.Raw {
		switch domain {
		case "music":
			params.Prompt = "TrackType: Music, " + params.Prompt
		case "fx":
			params.Prompt = "TrackType: SFX, " + params.Prompt
		}
	}

	slog.Info("Stable Audio 3 prompt:           ", params.Prompt)
	slog.Info("Stable Audio 3 negative prompt:  ", params.NegativePrompt)
	slog.Info("    variant:          ", params.Variant)
	slog.Info("    strength:         ", params.Strength)
	slog.Info("    apg:              ", params.APG)
	slog.Info("    length:           ", params.Length)
	slog.Info("    seed:             ", params.Seed)
	slog.Info("    steps:            ", params.Steps)
	slog.Info("    sampler:          ", params.Sampler)

	return params, nil
}

func makeStableAudio3Filename(params *StableAudio3Params, timestamp int64) string {
	combined := ""
	if params.Prompt != "" {
		combined += truncate(params.Prompt, 100)
	}
	if params.Prompt != "" && params.NegativePrompt != "" {
		combined += "-"
	}
	if params.NegativePrompt != "" {
		combined += truncate(params.NegativePrompt, 100)
	}
	base := whitespaceRegex.ReplaceAllString(combined, "-")
	base = forwardSlashRegex.ReplaceAllString(base, "")
	// Strip ffmpeg URL-spec chars — torchaudio's ffmpeg backend (used for FLAC)
	// reads e.g. "TrackType:" as a protocol prefix and errors with "Protocol not found".
	base = stableAudio3FilenameUnsafeRegex.ReplaceAllString(base, "-")
	return fmt.Sprintf("saudio3-%s-%d.flac", base, timestamp)
}

func (cmd *StableAudio3Command) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	triggeringMessage := &discordgo.MessageReference{
		MessageID: cmd.Message.ID,
		ChannelID: cmd.Message.ChannelID,
	}

	parts := strings.Fields(strings.TrimSpace(cmd.Message.Content))
	if len(parts) < 2 {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, cmd.Usage(), triggeringMessage)
		return nil
	}
	params, err := ParseStableAudio3Args(parts[1:], cmd.Size, cmd.Domain)
	if err != nil {
		slog.Error("failed to parse Stable Audio 3 args: ", err)
		return err
	}

	timestamp := time.Now().Unix()
	outFile := makeStableAudio3Filename(params, timestamp)

	fp, err := discord.NewFilePollMessage(
		discord.ConcreteSession{Session: cmd.Session},
		cmd.Message.ChannelID,
		triggeringMessage.MessageID,
		1*time.Second,
	)
	if err != nil {
		return fmt.Errorf("failed to init progress poller: %w", err)
	}

	initMsg := fmt.Sprintf(
		"Generating Stable Audio 3 (%s) audio for prompt: `%s`...\r\nnegative prompt: `%s`",
		params.Variant, params.Prompt, params.NegativePrompt,
	)
	if err := fp.Start(initMsg); err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	progressFile := fp.FilePath

	// Pull init audio from attachments or replied-to message, just like .saudio.
	var initAudioPath string
	for _, att := range cmd.Message.Attachments {
		if strings.HasSuffix(att.Filename, ".wav") {
			initAudioPath, err = downloadAndSave(att.URL)
			if err != nil {
				slog.Error("failed to download init audio: ", err)
				return fmt.Errorf("failed to download audio input")
			}
			slog.Trace("Downloaded data into file: ", initAudioPath)
			break
		}
	}
	if initAudioPath == "" && cmd.Message.MessageReference != nil {
		refMsg, err := cmd.Session.ChannelMessage(
			cmd.Message.ChannelID,
			cmd.Message.MessageReference.MessageID,
		)
		if err != nil {
			slog.Warn("could not fetch referenced message: ", err)
		} else {
			for _, att := range refMsg.Attachments {
				if strings.HasSuffix(att.Filename, ".wav") {
					initAudioPath, err = downloadAndSave(att.URL)
					if err != nil {
						slog.Error("failed to download init audio: ", err)
						return fmt.Errorf("failed to download audio input from reply")
					}
					break
				}
			}
		}
	}

	cmdArgs := []string{
		"run",
		"generate.py",
		"--model", string(params.Variant),
		"--prompt", params.Prompt,
		"--negative_prompt", params.NegativePrompt,
		"--output", outFile,
		"--progress_file", progressFile,
		"--cfg_scale", fmt.Sprintf("%0.2f", params.Strength),
		"--apg_scale", fmt.Sprintf("%0.2f", params.APG),
		"--length", fmt.Sprintf("%0.2f", params.Length),
		"--seed", fmt.Sprintf("%d", params.Seed),
		"--steps", fmt.Sprintf("%d", params.Steps),
	}
	if initAudioPath != "" {
		slog.Info("Using Stable Audio 3 input audio file: ", initAudioPath)
		cmdArgs = append(cmdArgs, "--init_audio", initAudioPath)
	}
	command := exec.Command("uv", cmdArgs...)
	command.Stdout = os.Stdout
	command.Stderr = os.Stderr
	command.Dir = "./pyproject/stable-audio-3"

	if err := command.Run(); err != nil {
		err = fmt.Errorf("error during Stable Audio 3 generation: %w", err)
		if stopErr := fp.Stop(); stopErr != nil {
			err = fmt.Errorf("%w; during handling, another error occurred: %w", err, stopErr)
		}
		slog.Error(err.Error())

		errorMessage, createMessageErr := discord.NewMessage(discord.ConcreteSession{Session: cmd.Session}, cmd.Message.ChannelID)
		if createMessageErr != nil {
			err = fmt.Errorf("%w; when creating a new discord message, another error occurred: %w", err, createMessageErr)
			return err
		}
		if sendMessageErr := errorMessage.Create(err.Error()); sendMessageErr != nil {
			err = fmt.Errorf("%w; when sending the error message to discord, another error occurred: %w", err, sendMessageErr)
		}
		return err
	}

	file, err := os.Open("./pyproject/stable-audio-3/" + outFile)
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, "Failed to open output file: "+err.Error(), triggeringMessage)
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

	if _, err := cmd.Session.ChannelMessageSendComplex(cmd.Message.ChannelID, finalMessage); err != nil {
		cmd.Session.ChannelMessageSend(cmd.Message.ChannelID, "Failed to send file: "+err.Error())
		return err
	}

	return nil
}
