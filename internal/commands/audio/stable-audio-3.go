package audio

import (
	"errors"
	"fmt"
	"io"
	"net/http"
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
const StableAudio3Help = `Stable Audio 3 medium:

  .saudio3 / .sa3        → medium (tuned)
   └── --base            → medium-base (cfg 7, 50 steps)

Flags:
  -b  --base              un-post-trained base variant
  -s  --strength N        cfg_scale; default 3 (tuned) or 7 (base)
  -a  --apg N             apg_scale; default 1 (full APG); 0 = vanilla CFG
  -A  --amount N          audio2audio variation [0,1]; default 0.45 (0=preserve, 1=discard)
  -e  --extend N          with audio, append N seconds (mutually exclusive with --length)
  -i  --inpaint S:E       with audio, regen [S,E] second window. Decimals OK
  -l  --length S          clip length in seconds (default 30)
  -t  --steps N           diffusion steps; default 8 (tuned) or 50 (base)
  -S  --seed N            fixed RNG seed (default random)
  -m  --sampler NAME      pingpong (default), euler, dpmpp, rk4
  -n  --negative <words>  rest of line becomes the negative prompt

Examples:
  .saudio3 lo-fi hip hop
  .saudio3 --base dream pop synth
  .saudio3 --length 60 --seed 42 ambient drone
  .saudio3 continue this --extend 30        (with audio attached/replied)
  .saudio3 fill it --inpaint 10:20          (with audio attached/replied)`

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
	Amount         float64
	Prompt         string
	NegativePrompt string
	// PositivePrompts / NegativePrompts hold the per-segment prompts from the
	// ++ / -- syntax. Prompt / NegativePrompt remain the ", "-joined forms for
	// the small runner and display. The medium runner uses the lists directly.
	PositivePrompts []string
	NegativePrompts []string
	Seed            int64
	Steps           int64
	Sampler         string
	Base            bool
	Raw             bool
	ExtendLength    float64
	ExtendSet       bool
	InpaintStart    float64
	InpaintEnd      float64
	InpaintSet      bool
	Variant         StableAudio3Variant
	StrengthSet     bool
	StepsSet        bool
	LengthSet       bool
}

// Maximum duration each model size was trained on, per Stability's published spec.
// Requests longer than this get clamped — the model can't usefully extrapolate past
// its training context, and longer sequences just burn VRAM and time.
const (
	stableAudio3SmallMaxLength  = 120.0
	stableAudio3MediumMaxLength = 380.0
)

func stableAudio3MaxLength(size string) float64 {
	if size == "medium" {
		return stableAudio3MediumMaxLength
	}
	return stableAudio3SmallMaxLength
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

// isStableAudio3InitAudio reports whether a filename is an accepted --init_audio
// input. torchaudio's ffmpeg backend decodes anything in the shared audioExts
// set, so we gate on the same filename match the rest of the audio commands use.
func isStableAudio3InitAudio(filename string) bool {
	_, ok := hasAudioExt(filename)
	return ok
}

// resolveStableAudio3Variant maps (size, domain, base) to the upstream model name.
// Returns an error for combinations that don't exist in the upstream registry or
// that aren't currently runnable on this hardware.
func resolveStableAudio3Variant(size, domain string, base bool) (StableAudio3Variant, error) {
	if size == "medium" {
		// Medium isn't split by domain in the upstream registry. It runs through
		// the separate `stable-audio-3-medium` uv project, which loads the model
		// in fp16 and INT8-quantizes the DiT to fit in 10 GB VRAM.
		if base {
			return StableAudio3MediumBase, nil
		}
		return StableAudio3Medium, nil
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

// replyErr posts an error message as a reply to the triggering message and
// returns the same error so callers can short-circuit cleanly.
func (cmd *StableAudio3Command) replyErr(ref *discordgo.MessageReference, msg string) error {
	cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, msg, ref)
	return fmt.Errorf("%s", msg)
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
		Length:   30.0,
		APG:      1.0,
		Strength: 3.0,
		// init_noise_level: 1.0 in upstream means "discard the init audio
		// entirely" (math: noise = init*(1-1) + noise*1). 0.45 gives a tight
		// variation that still has room to take prompt direction.
		Amount:  0.45,
		Seed:    -1,
		Sampler: "pingpong",
	}

	i := 0
	// Prompts are collected as ordered segments. The line starts as one positive
	// segment; a standalone `++` token starts a new positive segment, `--` starts
	// a negative one, and `\++`/`\--` are literal `++`/`--` inside a segment.
	// `--negative`/`-n` behaves like `--`. Each segment becomes its own prompt so
	// the medium runner can attend to multiple prompts at once.
	var positives, negatives []string
	var seg []string
	negTarget := false
	flushSeg := func() {
		if len(seg) == 0 {
			return
		}
		joined := strings.Join(seg, " ")
		if negTarget {
			negatives = append(negatives, joined)
		} else {
			positives = append(positives, joined)
		}
		seg = nil
	}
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
			params.LengthSet = true
			i += 2

		case "--strength", "-s":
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

		case "--amount", "-A":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --amount")
			}
			v, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil || v < 0.0 || v > 1.0 {
				return nil, fmt.Errorf("invalid amount %q (must be between 0.0 and 1.0)", args[i+1])
			}
			params.Amount = v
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

		case "--steps", "-t":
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

		case "--extend", "-e":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --extend (seconds to add, e.g. --extend 30)")
			}
			v, err := strconv.ParseFloat(args[i+1], 64)
			if err != nil || v <= 0.0 {
				return nil, fmt.Errorf("invalid extend amount: %v (must be > 0)", args[i+1])
			}
			params.ExtendLength = v
			params.ExtendSet = true
			i += 2

		case "--inpaint", "-i":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --inpaint (need START:END)")
			}
			parts := strings.SplitN(args[i+1], ":", 2)
			if len(parts) != 2 {
				return nil, fmt.Errorf("invalid --inpaint %q (need START:END in seconds, e.g. 10:20 or 10.5:20.0)", args[i+1])
			}
			start, err := strconv.ParseFloat(parts[0], 64)
			if err != nil || start < 0 {
				return nil, fmt.Errorf("invalid inpaint start: %v", parts[0])
			}
			end, err := strconv.ParseFloat(parts[1], 64)
			if err != nil || end <= start {
				return nil, fmt.Errorf("invalid inpaint end %v (must be > start)", parts[1])
			}
			params.InpaintStart = start
			params.InpaintEnd = end
			params.InpaintSet = true
			i += 2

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
			flushSeg()
			negTarget = true
			i++

		default:
			switch args[i] {
			case "++":
				flushSeg()
				negTarget = false
			case "--":
				flushSeg()
				negTarget = true
			case `\++`:
				seg = append(seg, "++")
			case `\--`:
				seg = append(seg, "--")
			default:
				seg = append(seg, args[i])
			}
			i++
		}
	}

	variant, err := resolveStableAudio3Variant(size, domain, params.Base)
	if err != nil {
		return nil, err
	}
	params.Variant = variant

	// Mode flags carry their own length semantics, so --length is meaningless
	// alongside them. Reject the combination instead of silently picking one.
	if params.ExtendSet && params.InpaintSet {
		return nil, fmt.Errorf("--extend and --inpaint are mutually exclusive")
	}
	if params.LengthSet && (params.ExtendSet || params.InpaintSet) {
		return nil, fmt.Errorf("--length cannot be used with --extend or --inpaint (each specifies its own length)")
	}

	maxLen := stableAudio3MaxLength(size)
	if params.Length > maxLen {
		slog.Info(fmt.Sprintf(
			"Stable Audio 3: requested length %.1fs exceeds %s max %.1fs; clamping",
			params.Length, size, maxLen,
		))
		params.Length = maxLen
	}
	// ExtendLength is a delta (seconds to add); the final-target clamp against
	// maxLen happens in Apply() once we know the input audio's duration.

	// Tuned (step-distilled) variants degrade at high CFG and like ~3.0; base
	// variants were trained for ~7.0 and look weak/under-guided at 3.0. Auto-flip
	// the default per variant unless the user set --strength explicitly.
	if !params.StrengthSet {
		if params.Base {
			params.Strength = 7.0
		} else {
			params.Strength = 3.0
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

	flushSeg()
	params.PositivePrompts = positives
	params.NegativePrompts = negatives
	// Back-compat single-string forms, used by the small runner, the output
	// filename, the TrackType prefix and logging. Multiple segments join with ", ".
	params.Prompt = strings.Join(positives, ", ")
	params.NegativePrompt = strings.Join(negatives, ", ")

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
	slog.Info("    amount:           ", params.Amount)
	slog.Info("    length:           ", params.Length)
	slog.Info("    seed:             ", params.Seed)
	slog.Info("    steps:            ", params.Steps)
	slog.Info("    sampler:          ", params.Sampler)

	return params, nil
}

// probeAudioDuration returns the duration of an audio file in seconds via
// ffprobe. ffmpeg is already a dependency of this command (used for the opus
// transcode), so requiring ffprobe alongside it is reasonable.
func probeAudioDuration(path string) (float64, error) {
	out, err := exec.Command("ffprobe", "-v", "error",
		"-show_entries", "format=duration",
		"-of", "default=noprint_wrappers=1:nokey=1",
		path,
	).Output()
	if err != nil {
		return 0, fmt.Errorf("ffprobe failed for %q: %w", path, err)
	}
	return strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
}

// stableAudio3RunOptions captures everything needed to invoke generate.py once.
type stableAudio3RunOptions struct {
	Variant         StableAudio3Variant
	Prompt          string
	NegativePrompt  string
	PositivePrompts []string // medium runner: multi-prompt conditioning
	NegativePrompts []string
	OutputFile      string // relative to projectDir
	ProgressFile    string
	Strength        float64
	APG             float64
	Amount          float64
	Length          float64
	Seed            int64
	Steps           int64

	InitAudioPath    string
	InpaintAudioPath string
	InpaintStart     float64
	InpaintEnd       float64
}

func runStableAudio3Generate(projectDir string, opts stableAudio3RunOptions) error {
	cmdArgs := []string{
		"run", "generate.py",
		"--model", string(opts.Variant),
	}
	// The medium runner accepts repeatable --prompt/--negative_prompt and attends
	// to all of them at once. The small runner only understands a single prompt,
	// so fall back to the ", "-joined forms there.
	isMedium := opts.Variant == StableAudio3Medium || opts.Variant == StableAudio3MediumBase
	if isMedium && len(opts.PositivePrompts) > 0 {
		for _, p := range opts.PositivePrompts {
			cmdArgs = append(cmdArgs, "--prompt", p)
		}
		for _, n := range opts.NegativePrompts {
			cmdArgs = append(cmdArgs, "--negative_prompt", n)
		}
	} else {
		cmdArgs = append(cmdArgs, "--prompt", opts.Prompt, "--negative_prompt", opts.NegativePrompt)
	}
	cmdArgs = append(cmdArgs,
		"--output", opts.OutputFile,
		"--cfg_scale", fmt.Sprintf("%0.2f", opts.Strength),
		"--apg_scale", fmt.Sprintf("%0.2f", opts.APG),
		"--init_noise_level", fmt.Sprintf("%0.3f", opts.Amount),
		"--length", fmt.Sprintf("%0.2f", opts.Length),
		"--seed", fmt.Sprintf("%d", opts.Seed),
		"--steps", fmt.Sprintf("%d", opts.Steps),
	)
	if opts.ProgressFile != "" {
		cmdArgs = append(cmdArgs, "--progress_file", opts.ProgressFile)
	}
	if opts.InitAudioPath != "" {
		cmdArgs = append(cmdArgs, "--init_audio", opts.InitAudioPath)
	}
	if opts.InpaintAudioPath != "" {
		cmdArgs = append(cmdArgs,
			"--inpaint_audio", opts.InpaintAudioPath,
			"--inpaint_start", fmt.Sprintf("%0.3f", opts.InpaintStart),
			"--inpaint_end", fmt.Sprintf("%0.3f", opts.InpaintEnd),
		)
	}
	command := exec.Command("uv", cmdArgs...)
	// Tee the child's output to our terminal AND a bounded tail buffer, so that
	// when the subprocess exits non-zero the error carries the actual Python
	// output (traceback, "Saved audio to...", VRAM lines) instead of a bare
	// "exit status 1". Passing the same writer value for both Stdout and Stderr
	// makes os/exec serialize the two streams onto it, avoiding a write race.
	tail := &tailWriter{max: stableAudio3TailBytes}
	sink := io.MultiWriter(os.Stdout, tail)
	command.Stdout = sink
	command.Stderr = sink
	command.Dir = projectDir
	if err := command.Run(); err != nil {
		// Dump the captured tail to the logs only — the Discord reply stays a
		// concise "exit status N" so we don't paste tracebacks into the channel.
		if captured := strings.TrimSpace(tail.String()); captured != "" {
			slog.Error(fmt.Sprintf("Stable Audio 3 subprocess output (tail):\n%s", captured))
		} else {
			slog.Error("Stable Audio 3 subprocess produced no output before exiting")
		}
		return err
	}
	return nil
}

// stableAudio3TailBytes bounds how much of the subprocess's trailing output we
// retain for error reporting. ~6 KB comfortably holds a Python traceback plus
// the surrounding context without buffering the whole (progress-spammy) run.
const stableAudio3TailBytes = 6000

// tailWriter is an io.Writer that keeps only the last `max` bytes written. The
// useful part of a crashing run — the exception at the bottom of a traceback —
// is always at the end, so retaining the tail is what we want.
type tailWriter struct {
	max int
	buf []byte
}

func (w *tailWriter) Write(p []byte) (int, error) {
	w.buf = append(w.buf, p...)
	if len(w.buf) > w.max {
		w.buf = w.buf[len(w.buf)-w.max:]
	}
	return len(p), nil
}

func (w *tailWriter) String() string { return string(w.buf) }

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
		if isStableAudio3InitAudio(att.Filename) {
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
				if isStableAudio3InitAudio(att.Filename) {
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

	// Medium uses a separate uv project that loads the model in fp16 (the
	// upstream order would briefly hold fp32 weights on GPU and OOM a 10 GB
	// card). Small variants stay on the original project.
	projectDir := "./pyproject/stable-audio-3"
	if cmd.Size == "medium" {
		projectDir = "./pyproject/stable-audio-3-medium"
	}

	// --extend and --inpaint both need attached audio (their mutual-exclusion
	// and conflict-with-length are already validated in the parser).
	if (params.ExtendSet || params.InpaintSet) && initAudioPath == "" {
		return cmd.replyErr(triggeringMessage, "--extend / --inpaint require an attached or replied-to audio file")
	}

	maxLen := stableAudio3MaxLength(cmd.Size)

	// Build the base run options shared across all modes.
	baseOpts := stableAudio3RunOptions{
		Variant:         params.Variant,
		Prompt:          params.Prompt,
		NegativePrompt:  params.NegativePrompt,
		PositivePrompts: params.PositivePrompts,
		NegativePrompts: params.NegativePrompts,
		ProgressFile:    progressFile,
		Strength:        params.Strength,
		APG:             params.APG,
		Amount:          params.Amount,
		Seed:            params.Seed,
		Steps:           params.Steps,
	}

	// runOne fires a single subprocess and translates failures into a user-facing reply.
	runOne := func(opts stableAudio3RunOptions, label string) error {
		slog.Info(fmt.Sprintf("Stable Audio 3 pass: %s → %s", label, opts.OutputFile))
		if err := runStableAudio3Generate(projectDir, opts); err != nil {
			err = fmt.Errorf("error during Stable Audio 3 %s: %w", label, err)
			slog.Error(err.Error())
			if stopErr := fp.Stop(); stopErr != nil {
				err = fmt.Errorf("%w; during handling, another error occurred: %w", err, stopErr)
			}
			errorMessage, createMessageErr := discord.NewMessage(discord.ConcreteSession{Session: cmd.Session}, cmd.Message.ChannelID)
			if createMessageErr != nil {
				return fmt.Errorf("%w; failed to create discord error message: %w", err, createMessageErr)
			}
			if sendMessageErr := errorMessage.Create(err.Error()); sendMessageErr != nil {
				return fmt.Errorf("%w; failed to send discord error message: %w", err, sendMessageErr)
			}
			return err
		}
		return nil
	}

	switch {
	case params.InpaintSet:
		// Single inpaint pass. Length matches input duration (we preserve everything
		// outside the masked region, so output length = input length).
		inputDuration, err := probeAudioDuration(initAudioPath)
		if err != nil {
			return cmd.replyErr(triggeringMessage, "failed to probe input audio duration: "+err.Error())
		}
		opts := baseOpts
		opts.Length = inputDuration
		opts.OutputFile = outFile
		opts.InpaintAudioPath = initAudioPath
		opts.InpaintStart = params.InpaintStart
		opts.InpaintEnd = params.InpaintEnd
		if err := runOne(opts, "inpaint"); err != nil {
			return err
		}

	case params.ExtendSet:
		// Single extend pass. ExtendLength is additive: input + N seconds.
		// Input preserved sample-accurate; tail generated to the new total.
		inputDuration, err := probeAudioDuration(initAudioPath)
		if err != nil {
			return cmd.replyErr(triggeringMessage, "failed to probe input audio duration: "+err.Error())
		}
		targetLength := inputDuration + params.ExtendLength
		if targetLength > maxLen {
			slog.Info(fmt.Sprintf(
				"Stable Audio 3: extend target %.1fs (input %.1fs + extend %.1fs) exceeds %s max %.1fs; clamping",
				targetLength, inputDuration, params.ExtendLength, cmd.Size, maxLen,
			))
			targetLength = maxLen
		}
		if targetLength <= inputDuration {
			return cmd.replyErr(triggeringMessage, fmt.Sprintf(
				"input audio (%.1fs) already at or above %s max %.1fs; nothing to extend",
				inputDuration, cmd.Size, maxLen,
			))
		}
		opts := baseOpts
		opts.Length = targetLength
		opts.OutputFile = outFile
		opts.InpaintAudioPath = initAudioPath
		opts.InpaintStart = inputDuration
		opts.InpaintEnd = targetLength
		if err := runOne(opts, "extend"); err != nil {
			return err
		}

	case initAudioPath != "":
		// Smart audio-attached path. If user wants a length longer than the
		// input, do two passes: vary the original, then extend it. Otherwise
		// single audio2audio at max(--length, input_duration).
		inputDuration, err := probeAudioDuration(initAudioPath)
		if err != nil {
			return cmd.replyErr(triggeringMessage, "failed to probe input audio duration: "+err.Error())
		}
		effectiveLength := params.Length
		if effectiveLength < inputDuration {
			effectiveLength = inputDuration
		}
		if effectiveLength > maxLen {
			effectiveLength = maxLen
		}

		if effectiveLength > inputDuration+0.5 {
			// Two-pass: audio2audio variation, then extend the result.
			tmpFile := fmt.Sprintf("saudio3-tmp-%d.flac", timestamp)
			tmpPath := projectDir + "/" + tmpFile

			variationOpts := baseOpts
			variationOpts.Length = inputDuration
			variationOpts.OutputFile = tmpFile
			variationOpts.InitAudioPath = initAudioPath
			if err := runOne(variationOpts, "audio2audio (1/2)"); err != nil {
				return err
			}

			extendOpts := baseOpts
			extendOpts.Length = effectiveLength
			extendOpts.OutputFile = outFile
			extendOpts.InpaintAudioPath = tmpFile // generate.py runs in projectDir
			extendOpts.InpaintStart = inputDuration
			extendOpts.InpaintEnd = effectiveLength
			if err := runOne(extendOpts, "extend (2/2)"); err != nil {
				return err
			}
			if err := os.Remove(tmpPath); err != nil {
				slog.Warn("could not remove temp file: ", err)
			}
		} else {
			// Single audio2audio pass.
			opts := baseOpts
			opts.Length = effectiveLength
			opts.OutputFile = outFile
			opts.InitAudioPath = initAudioPath
			if err := runOne(opts, "audio2audio"); err != nil {
				return err
			}
		}

	default:
		// Pure prompt-to-audio.
		opts := baseOpts
		opts.Length = params.Length
		opts.OutputFile = outFile
		if err := runOne(opts, "generate"); err != nil {
			return err
		}
	}

	// If the FLAC won't fit the channel's upload limit, transcode to Opus at
	// 128 kbps stereo (transparent for music). At 128 kbps, even a 6-min clip
	// is under 6 MB, which clears any tier.
	uploadPath := projectDir + "/" + outFile
	uploadName := outFile
	limit := discord.UploadLimitBytes(cmd.Session, cmd.Message.GuildID)
	if stat, statErr := os.Stat(uploadPath); statErr == nil && stat.Size() > limit {
		slog.Info(fmt.Sprintf(
			"FLAC %.2f MB exceeds upload limit %.2f MB; transcoding to Opus 128k",
			float64(stat.Size())/1024/1024, float64(limit)/1024/1024,
		))
		opusPath, opusName, err := transcodeFLACToOpus(uploadPath, outFile)
		if err != nil {
			cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
				"Failed to transcode oversized FLAC to Opus: "+err.Error(), triggeringMessage)
			return fmt.Errorf("ffmpeg transcode failed: %w", err)
		}
		uploadPath, uploadName = opusPath, opusName
	}

	// Attempt the upload. The tier-based limit above is only a guess (DMs and
	// edge cases can be stricter), so if Discord rejects the FLAC with 413
	// Payload Too Large, transcode to Opus and retry once.
	err = sendFileReply(cmd.Session, cmd.Message.ChannelID, triggeringMessage, uploadPath, uploadName)
	if err != nil && isPayloadTooLarge(err) && strings.HasSuffix(uploadPath, ".flac") {
		slog.Info("Discord returned 413 for FLAC upload; transcoding to Opus 128k and retrying")
		opusPath, opusName, terr := transcodeFLACToOpus(uploadPath, outFile)
		if terr != nil {
			cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
				"Failed to transcode oversized FLAC to Opus: "+terr.Error(), triggeringMessage)
			return fmt.Errorf("ffmpeg transcode failed: %w", terr)
		}
		err = sendFileReply(cmd.Session, cmd.Message.ChannelID, triggeringMessage, opusPath, opusName)
	}
	if err != nil {
		cmd.Session.ChannelMessageSend(cmd.Message.ChannelID, "Failed to send file: "+err.Error())
		return err
	}

	return nil
}

// transcodeFLACToOpus encodes the FLAC at flacPath to Opus 128 kbps stereo
// (VBR), returning the new file path and the display name derived from outFile.
func transcodeFLACToOpus(flacPath, outFile string) (opusPath, opusName string, err error) {
	opusPath = strings.TrimSuffix(flacPath, ".flac") + ".opus"
	opusName = strings.TrimSuffix(outFile, ".flac") + ".opus"
	ffmpeg := exec.Command("ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
		"-i", flacPath, "-c:a", "libopus", "-b:a", "128k", "-vbr", "on", opusPath)
	ffmpeg.Stdout = os.Stdout
	ffmpeg.Stderr = os.Stderr
	if err := ffmpeg.Run(); err != nil {
		return "", "", err
	}
	return opusPath, opusName, nil
}

// sendFileReply uploads the file at path as a reply, closing it before return.
func sendFileReply(session *discordgo.Session, channelID string, ref *discordgo.MessageReference, path, name string) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	_, err = session.ChannelMessageSendComplex(channelID, &discordgo.MessageSend{
		Files:     []*discordgo.File{{Name: name, Reader: file}},
		Reference: ref,
	})
	return err
}

// isPayloadTooLarge reports whether err is a Discord REST error with HTTP 413.
func isPayloadTooLarge(err error) bool {
	var restErr *discordgo.RESTError
	return errors.As(err, &restErr) &&
		restErr.Response != nil &&
		restErr.Response.StatusCode == http.StatusRequestEntityTooLarge
}
