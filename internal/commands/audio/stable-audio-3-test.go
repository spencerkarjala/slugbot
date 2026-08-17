package audio

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	"slugbot/internal/discord"
	"slugbot/internal/io/slog"

	"github.com/bwmarrin/discordgo"
)

// StableAudio3TestCommand is the dispatcher for .saudio3test subcommands. Each
// subcommand runs a different kind of intervention against the loaded
// stable-audio-3 autoencoder. Currently only `shuffle` is implemented;
// future siblings (blend, invert, …) plug in via the switch in Apply.
//
// All patching lives in the manipulate.py subprocess, so the working .saudio3
// path and the upstream package files are untouched.
type StableAudio3TestCommand struct {
	commands.Command
	traits.Promptable
}

// Forked project dir — its own pyproject/venv/upstream copy, so the network
// internals (bottleneck, decoder, etc.) can be modified directly without
// touching the working stable-audio-3-medium setup.
const stableAudio3TestProjectDir = "./pyproject/stable-audio-3-test"

func (c *StableAudio3TestCommand) Usage() string {
	return "Usage: `.saudio3test <subcommand> [flags]`\n" +
		"```\n" +
		"Subcommands:\n" +
		"  shuffle [--clusters K] [--layer N]\n" +
		"          Autoencoder roundtrip with on-manifold timestep shuffle.\n" +
		"          Reply to / attach a .wav/.mp3/.flac.\n" +
		"\n" +
		"          --clusters K  K=1 (default) = full random shuffle of every\n" +
		"                        frame. K>1 = k-means into K groups by similarity,\n" +
		"                        group same-label frames adjacent in first-appearance\n" +
		"                        order.\n" +
		"          --layer N     decoder.layers[N] hook site (omit = bottleneck).\n" +
		"                        medium model: 1=Linear out (1536 ch), 3=TRB out (512 ch).\n" +
		"\n" +
		"  mix [gain_a] [gain_b]\n" +
		"          Latent-space mix of two audio clips. Encode both, tile the shorter\n" +
		"          latent to match the longer (output = max length), blend as\n" +
		"          gain_a*A + gain_b*B, decode. Clip A = most recent audio source\n" +
		"          (replied-to message's attachments top-to-bottom, then channel\n" +
		"          history newest-first); B = next-most-recent. Default 0.5 0.5.\n" +
		"          Negative gains allowed (phase-invert in latent space).\n" +
		"\n" +
		"  transform <prompt> [--envelope F] [--amount F] [--strength F]\n" +
		"            [--seed N] [--renormalize]\n" +
		"          Audio2audio with envelope-shaped init noise. Same pipeline as\n" +
		"          the production .saudio3 audio2audio path; reply to / attach a\n" +
		"          .wav/.mp3/.flac. The init noise tensor gets multiplied by an\n" +
		"          envelope follower (8ms attack / 100ms decay) computed from the\n" +
		"          input audio.\n" +
		"\n" +
		"          --envelope F   [-1..1] -1 = noise concentrated away from peaks,\n" +
		"                         0 = uniform (vanilla a2a), +1 = noise at peaks.\n" +
		"                         Default 0.\n" +
		"          --amount F     init noise level. Default 0.45.\n" +
		"          --strength F   cfg_scale. Default 3.\n" +
		"          --seed N       RNG seed. Default random.\n" +
		"          --renormalize  rescale so global noise std stays 1.0\n" +
		"                         (decouples --envelope from --amount). Off by default.\n" +
		"```"
}

func (c *StableAudio3TestCommand) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}
	return nil
}

// shuffleParams captures the resolved flags for the `shuffle` subcommand.
type shuffleParams struct {
	Clusters int64 // K for k-means. 1 = full random shuffle.
	Layer    int64
	LayerSet bool
}

// mixParams captures the resolved positional args for the `mix` subcommand.
type mixParams struct {
	GainA float64
	GainB float64
}

// transformParams captures the resolved flags for the `transform` subcommand.
type transformParams struct {
	Prompt      string
	Envelope    float64
	Amount      float64
	Strength    float64
	Seed        int64
	SeedSet     bool
	Renormalize bool
}

// parseTransformArgs collects --envelope/--amount/--strength/--seed and the
// --renormalize boolean flag; everything else joins to form the prompt.
func parseTransformArgs(fields []string) (*transformParams, error) {
	p := &transformParams{Envelope: 0.0, Amount: 0.45, Strength: 3.0}
	var promptWords []string
	for i := 0; i < len(fields); i++ {
		f := fields[i]
		switch f {
		case "--renormalize":
			p.Renormalize = true
		case "--envelope", "--amount", "--strength", "--seed":
			if i+1 >= len(fields) {
				return nil, fmt.Errorf("missing value for %s", f)
			}
			v := fields[i+1]
			i++
			switch f {
			case "--envelope":
				x, err := strconv.ParseFloat(v, 64)
				if err != nil {
					return nil, fmt.Errorf("invalid --envelope: %v", err)
				}
				p.Envelope = x
			case "--amount":
				x, err := strconv.ParseFloat(v, 64)
				if err != nil {
					return nil, fmt.Errorf("invalid --amount: %v", err)
				}
				p.Amount = x
			case "--strength":
				x, err := strconv.ParseFloat(v, 64)
				if err != nil {
					return nil, fmt.Errorf("invalid --strength: %v", err)
				}
				p.Strength = x
			case "--seed":
				n, err := strconv.ParseInt(v, 10, 64)
				if err != nil {
					return nil, fmt.Errorf("invalid --seed: %v", err)
				}
				p.Seed = n
				p.SeedSet = true
			}
		default:
			promptWords = append(promptWords, f)
		}
	}
	p.Prompt = strings.TrimSpace(strings.Join(promptWords, " "))
	if p.Prompt == "" {
		return nil, fmt.Errorf("transform requires a prompt")
	}
	if p.Envelope < -1 || p.Envelope > 1 {
		return nil, fmt.Errorf("--envelope must be in [-1, 1]")
	}
	if p.Amount < 0 || p.Amount > 1 {
		return nil, fmt.Errorf("--amount must be in [0, 1]")
	}
	return p, nil
}

// parseMixArgs reads up to two positional floats: gain_a, gain_b. Negative
// values are allowed (phase-invert in latent space). Missing args default to
// 0.5 each.
func parseMixArgs(fields []string) (*mixParams, error) {
	p := &mixParams{GainA: 0.5, GainB: 0.5}
	if len(fields) >= 1 {
		x, err := strconv.ParseFloat(fields[0], 64)
		if err != nil {
			return nil, fmt.Errorf("invalid gain_a: %v", err)
		}
		p.GainA = x
	}
	if len(fields) >= 2 {
		x, err := strconv.ParseFloat(fields[1], 64)
		if err != nil {
			return nil, fmt.Errorf("invalid gain_b: %v", err)
		}
		p.GainB = x
	}
	return p, nil
}

// parseShuffleArgs reads --clusters and --layer; anything else is ignored.
func parseShuffleArgs(fields []string) (*shuffleParams, error) {
	p := &shuffleParams{Clusters: 1}
	for i := 0; i < len(fields); i++ {
		f := fields[i]
		switch f {
		case "--clusters", "--layer":
			if i+1 >= len(fields) {
				return nil, fmt.Errorf("missing value for %s", f)
			}
			v := fields[i+1]
			i++
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid %s: %v", f, err)
			}
			switch f {
			case "--clusters":
				p.Clusters = n
			case "--layer":
				p.Layer = n
				p.LayerSet = true
			}
		}
	}
	if p.Clusters < 1 {
		return nil, fmt.Errorf("--clusters must be ≥ 1")
	}
	return p, nil
}

// collectAudioURL finds a single audio file: the replied-to message, then this
// message's own attachments, then the most recent audio in channel history.
// Same lookup order as .scodi2.
func (c *StableAudio3TestCommand) collectAudioURL() (string, error) {
	if c.Message.MessageReference != nil {
		ref, err := c.Session.ChannelMessage(c.Message.ChannelID, c.Message.MessageReference.MessageID)
		if err != nil {
			return "", fmt.Errorf("could not fetch replied-to message: %w", err)
		}
		if urls := audioURLs(ref.Attachments); len(urls) > 0 {
			return urls[0], nil
		}
	}
	if urls := audioURLs(c.Message.Attachments); len(urls) > 0 {
		return urls[0], nil
	}
	msgs, err := c.Session.ChannelMessages(c.Message.ChannelID, 50, "", "", "")
	if err != nil {
		return "", fmt.Errorf("could not fetch chat history: %w", err)
	}
	for _, m := range msgs {
		if m.ID == c.Message.ID {
			continue
		}
		if urls := audioURLs(m.Attachments); len(urls) > 0 {
			return urls[0], nil
		}
	}
	return "", fmt.Errorf("need a .wav/.mp3/.flac (reply to one, attach one, or have one in recent history)")
}

func makeShuffleFilename(srcName string, p *shuffleParams, ts int64) string {
	base := truncate(srcName, 80)
	base = whitespaceRegex.ReplaceAllString(base, "-")
	base = forwardSlashRegex.ReplaceAllString(base, "")
	base = stableAudio3FilenameUnsafeRegex.ReplaceAllString(base, "-")
	siteTag := "bn"
	if p.LayerSet {
		siteTag = fmt.Sprintf("L%d", p.Layer)
	}
	return fmt.Sprintf("saudio3test-%s-shuffle-c%d-%s-%d.flac", base, p.Clusters, siteTag, ts)
}

func runShuffleRoundtrip(projectDir, inputPath, outFile, progressFile string, p *shuffleParams) error {
	args := []string{
		"run", "manipulate.py",
		"--model", "medium",
		"--input", inputPath,
		"--output", outFile,
		"--clusters", strconv.FormatInt(p.Clusters, 10),
	}
	if p.LayerSet {
		args = append(args, "--layer", strconv.FormatInt(p.Layer, 10))
	}
	if progressFile != "" {
		args = append(args, "--progress_file", progressFile)
	}

	tail := &tailWriter{max: stableAudio3TailBytes}
	sink := io.MultiWriter(os.Stdout, tail)
	cmd := exec.Command("uv", args...)
	cmd.Stdout = sink
	cmd.Stderr = sink
	cmd.Dir = projectDir
	if err := cmd.Run(); err != nil {
		if captured := strings.TrimSpace(tail.String()); captured != "" {
			slog.Error(fmt.Sprintf("saudio3test subprocess output (tail):\n%s", captured))
		} else {
			slog.Error("saudio3test subprocess produced no output before exiting")
		}
		return err
	}
	return nil
}

func (cmd *StableAudio3TestCommand) Apply() error {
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
	sub := parts[1]
	rest := parts[2:]
	switch sub {
	case "shuffle":
		return cmd.applyShuffle(rest, triggeringMessage)
	case "mix":
		return cmd.applyMix(rest, triggeringMessage)
	case "transform":
		return cmd.applyTransform(rest, triggeringMessage)
	default:
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
			fmt.Sprintf("unknown subcommand `%s`.\n%s", sub, cmd.Usage()), triggeringMessage)
		return fmt.Errorf("unknown saudio3test subcommand: %s", sub)
	}
}

func makeMixFilename(srcAName string, p *mixParams, ts int64) string {
	base := truncate(srcAName, 80)
	base = whitespaceRegex.ReplaceAllString(base, "-")
	base = forwardSlashRegex.ReplaceAllString(base, "")
	base = stableAudio3FilenameUnsafeRegex.ReplaceAllString(base, "-")
	return fmt.Sprintf("saudio3test-%s-mix-gA%g-gB%g-%d.flac", base, p.GainA, p.GainB, ts)
}

func runMixRoundtrip(projectDir, inputA, inputB, outFile, progressFile string, p *mixParams) error {
	args := []string{
		"run", "mix.py",
		"--model", "medium",
		"--input_a", inputA,
		"--input_b", inputB,
		"--output", outFile,
		"--gain_a", fmt.Sprintf("%g", p.GainA),
		"--gain_b", fmt.Sprintf("%g", p.GainB),
	}
	if progressFile != "" {
		args = append(args, "--progress_file", progressFile)
	}

	tail := &tailWriter{max: stableAudio3TailBytes}
	sink := io.MultiWriter(os.Stdout, tail)
	cmd := exec.Command("uv", args...)
	cmd.Stdout = sink
	cmd.Stderr = sink
	cmd.Dir = projectDir
	if err := cmd.Run(); err != nil {
		if captured := strings.TrimSpace(tail.String()); captured != "" {
			slog.Error(fmt.Sprintf("saudio3test mix subprocess output (tail):\n%s", captured))
		} else {
			slog.Error("saudio3test mix subprocess produced no output before exiting")
		}
		return err
	}
	return nil
}

func (cmd *StableAudio3TestCommand) applyMix(rest []string, triggeringMessage *discordgo.MessageReference) error {
	params, err := parseMixArgs(rest)
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error()+"\n"+cmd.Usage(), triggeringMessage)
		return err
	}

	fp, err := discord.NewFilePollMessage(
		discord.ConcreteSession{Session: cmd.Session},
		cmd.Message.ChannelID,
		triggeringMessage.MessageID,
		1*time.Second,
	)
	if err != nil {
		return fmt.Errorf("failed to init progress poller: %w", err)
	}
	if err := fp.Start("Looking up two audio files…"); err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	urlA, urlB, err := collectTwoAudioURLs(cmd.Session, cmd.Message)
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	srcAName := filenameFromURL(urlA)
	srcBName := filenameFromURL(urlB)
	if updateErr := fp.Message.Update(fmt.Sprintf("Mixing `%s` × `%s` (gainA=%g gainB=%g)…",
		srcAName, srcBName, params.GainA, params.GainB)); updateErr != nil {
		slog.Warn("failed to update poll message: ", updateErr)
	}

	pathA, err := downloadAudioFile(urlA)
	if err != nil {
		return fmt.Errorf("failed to download clip A: %w", err)
	}
	defer os.Remove(pathA)
	pathB, err := downloadAudioFile(urlB)
	if err != nil {
		return fmt.Errorf("failed to download clip B: %w", err)
	}
	defer os.Remove(pathB)

	timestamp := time.Now().Unix()
	outFile := makeMixFilename(srcAName, params, timestamp)

	if err := runMixRoundtrip(stableAudio3TestProjectDir, pathA, pathB, outFile, fp.FilePath, params); err != nil {
		err = fmt.Errorf("error during saudio3test mix: %w", err)
		slog.Error(err.Error())
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	uploadPath := stableAudio3TestProjectDir + "/" + outFile
	uploadName := outFile
	defer os.Remove(uploadPath)

	// Same upload handling as shuffle: FLAC→Opus transcode on oversize / 413.
	limit := discord.UploadLimitBytes(cmd.Session, cmd.Message.GuildID)
	if stat, statErr := os.Stat(uploadPath); statErr == nil && stat.Size() > limit {
		opusPath, opusName, terr := transcodeFLACToOpus(uploadPath, outFile)
		if terr != nil {
			cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
				"Failed to transcode oversized FLAC to Opus: "+terr.Error(), triggeringMessage)
			return fmt.Errorf("ffmpeg transcode failed: %w", terr)
		}
		defer os.Remove(opusPath)
		uploadPath, uploadName = opusPath, opusName
	}

	sendErr := sendFileReply(cmd.Session, cmd.Message.ChannelID, triggeringMessage, uploadPath, uploadName)
	if sendErr != nil && isPayloadTooLarge(sendErr) && strings.HasSuffix(uploadPath, ".flac") {
		opusPath, opusName, terr := transcodeFLACToOpus(uploadPath, outFile)
		if terr != nil {
			cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
				"Failed to transcode oversized FLAC to Opus: "+terr.Error(), triggeringMessage)
			return fmt.Errorf("ffmpeg transcode failed: %w", terr)
		}
		defer os.Remove(opusPath)
		sendErr = sendFileReply(cmd.Session, cmd.Message.ChannelID, triggeringMessage, opusPath, opusName)
	}
	if sendErr != nil {
		cmd.Session.ChannelMessageSend(cmd.Message.ChannelID, "Failed to send file: "+sendErr.Error())
		return sendErr
	}
	return nil
}

func makeTransformFilename(srcName string, p *transformParams, ts int64) string {
	base := truncate(srcName, 60)
	base = whitespaceRegex.ReplaceAllString(base, "-")
	base = forwardSlashRegex.ReplaceAllString(base, "")
	base = stableAudio3FilenameUnsafeRegex.ReplaceAllString(base, "-")
	prompt := truncate(p.Prompt, 40)
	prompt = whitespaceRegex.ReplaceAllString(prompt, "-")
	prompt = forwardSlashRegex.ReplaceAllString(prompt, "")
	prompt = stableAudio3FilenameUnsafeRegex.ReplaceAllString(prompt, "-")
	renormTag := ""
	if p.Renormalize {
		renormTag = "-renorm"
	}
	return fmt.Sprintf("saudio3test-%s-transform-%s-e%g-a%g-s%g%s-%d.flac",
		base, prompt, p.Envelope, p.Amount, p.Strength, renormTag, ts)
}

func runTransform(projectDir, inputPath, outFile, progressFile string, p *transformParams) error {
	args := []string{
		"run", "transform.py",
		"--model", "medium",
		"--input", inputPath,
		"--output", outFile,
		"--prompt", p.Prompt,
		"--envelope", fmt.Sprintf("%g", p.Envelope),
		"--amount", fmt.Sprintf("%g", p.Amount),
		"--strength", fmt.Sprintf("%g", p.Strength),
	}
	if p.SeedSet {
		args = append(args, "--seed", strconv.FormatInt(p.Seed, 10))
	}
	if p.Renormalize {
		args = append(args, "--renormalize")
	}
	if progressFile != "" {
		args = append(args, "--progress_file", progressFile)
	}

	tail := &tailWriter{max: stableAudio3TailBytes}
	sink := io.MultiWriter(os.Stdout, tail)
	cmd := exec.Command("uv", args...)
	cmd.Stdout = sink
	cmd.Stderr = sink
	cmd.Dir = projectDir
	if err := cmd.Run(); err != nil {
		if captured := strings.TrimSpace(tail.String()); captured != "" {
			slog.Error(fmt.Sprintf("saudio3test transform subprocess output (tail):\n%s", captured))
		} else {
			slog.Error("saudio3test transform subprocess produced no output before exiting")
		}
		return err
	}
	return nil
}

func (cmd *StableAudio3TestCommand) applyTransform(rest []string, triggeringMessage *discordgo.MessageReference) error {
	params, err := parseTransformArgs(rest)
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error()+"\n"+cmd.Usage(), triggeringMessage)
		return err
	}

	fp, err := discord.NewFilePollMessage(
		discord.ConcreteSession{Session: cmd.Session},
		cmd.Message.ChannelID,
		triggeringMessage.MessageID,
		1*time.Second,
	)
	if err != nil {
		return fmt.Errorf("failed to init progress poller: %w", err)
	}
	if err := fp.Start("Looking up an audio file…"); err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	url, err := cmd.collectAudioURL()
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	srcName := filenameFromURL(url)
	renormTag := ""
	if params.Renormalize {
		renormTag = " renorm"
	}
	if updateErr := fp.Message.Update(fmt.Sprintf("Transforming `%s` (env=%g a=%g s=%g%s)…",
		srcName, params.Envelope, params.Amount, params.Strength, renormTag)); updateErr != nil {
		slog.Warn("failed to update poll message: ", updateErr)
	}

	inputPath, err := downloadAudioFile(url)
	if err != nil {
		return fmt.Errorf("failed to download audio file: %w", err)
	}
	defer os.Remove(inputPath)

	timestamp := time.Now().Unix()
	outFile := makeTransformFilename(srcName, params, timestamp)

	if err := runTransform(stableAudio3TestProjectDir, inputPath, outFile, fp.FilePath, params); err != nil {
		err = fmt.Errorf("error during saudio3test transform: %w", err)
		slog.Error(err.Error())
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	uploadPath := stableAudio3TestProjectDir + "/" + outFile
	uploadName := outFile
	defer os.Remove(uploadPath)

	// Same upload handling as shuffle/mix: FLAC→Opus transcode on oversize / 413.
	limit := discord.UploadLimitBytes(cmd.Session, cmd.Message.GuildID)
	if stat, statErr := os.Stat(uploadPath); statErr == nil && stat.Size() > limit {
		opusPath, opusName, terr := transcodeFLACToOpus(uploadPath, outFile)
		if terr != nil {
			cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
				"Failed to transcode oversized FLAC to Opus: "+terr.Error(), triggeringMessage)
			return fmt.Errorf("ffmpeg transcode failed: %w", terr)
		}
		defer os.Remove(opusPath)
		uploadPath, uploadName = opusPath, opusName
	}

	sendErr := sendFileReply(cmd.Session, cmd.Message.ChannelID, triggeringMessage, uploadPath, uploadName)
	if sendErr != nil && isPayloadTooLarge(sendErr) && strings.HasSuffix(uploadPath, ".flac") {
		opusPath, opusName, terr := transcodeFLACToOpus(uploadPath, outFile)
		if terr != nil {
			cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
				"Failed to transcode oversized FLAC to Opus: "+terr.Error(), triggeringMessage)
			return fmt.Errorf("ffmpeg transcode failed: %w", terr)
		}
		defer os.Remove(opusPath)
		sendErr = sendFileReply(cmd.Session, cmd.Message.ChannelID, triggeringMessage, opusPath, opusName)
	}
	if sendErr != nil {
		cmd.Session.ChannelMessageSend(cmd.Message.ChannelID, "Failed to send file: "+sendErr.Error())
		return sendErr
	}
	return nil
}

func (cmd *StableAudio3TestCommand) applyShuffle(rest []string, triggeringMessage *discordgo.MessageReference) error {
	params, err := parseShuffleArgs(rest)
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error()+"\n"+cmd.Usage(), triggeringMessage)
		return err
	}

	fp, err := discord.NewFilePollMessage(
		discord.ConcreteSession{Session: cmd.Session},
		cmd.Message.ChannelID,
		triggeringMessage.MessageID,
		1*time.Second,
	)
	if err != nil {
		return fmt.Errorf("failed to init progress poller: %w", err)
	}
	if err := fp.Start("Looking up an audio file…"); err != nil {
		return fmt.Errorf("failed to start progress poller: %w", err)
	}
	defer fp.Stop()

	url, err := cmd.collectAudioURL()
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	srcName := filenameFromURL(url)
	site := "bottleneck"
	if params.LayerSet {
		site = fmt.Sprintf("layer %d", params.Layer)
	}
	if updateErr := fp.Message.Update(fmt.Sprintf("Shuffling `%s` (clusters=%d @ %s)…", srcName, params.Clusters, site)); updateErr != nil {
		slog.Warn("failed to update poll message: ", updateErr)
	}

	inputPath, err := downloadAudioFile(url)
	if err != nil {
		return fmt.Errorf("failed to download audio file: %w", err)
	}
	defer os.Remove(inputPath)

	timestamp := time.Now().Unix()
	outFile := makeShuffleFilename(srcName, params, timestamp)

	if err := runShuffleRoundtrip(stableAudio3TestProjectDir, inputPath, outFile, fp.FilePath, params); err != nil {
		err = fmt.Errorf("error during saudio3test shuffle: %w", err)
		slog.Error(err.Error())
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	uploadPath := stableAudio3TestProjectDir + "/" + outFile
	uploadName := outFile
	defer os.Remove(uploadPath)

	// Same upload handling as .saudio3 / .scodi2: proactively transcode an
	// oversized FLAC to Opus 128k, and if Discord still 413s, transcode + retry.
	limit := discord.UploadLimitBytes(cmd.Session, cmd.Message.GuildID)
	if stat, statErr := os.Stat(uploadPath); statErr == nil && stat.Size() > limit {
		opusPath, opusName, terr := transcodeFLACToOpus(uploadPath, outFile)
		if terr != nil {
			cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
				"Failed to transcode oversized FLAC to Opus: "+terr.Error(), triggeringMessage)
			return fmt.Errorf("ffmpeg transcode failed: %w", terr)
		}
		defer os.Remove(opusPath)
		uploadPath, uploadName = opusPath, opusName
	}

	sendErr := sendFileReply(cmd.Session, cmd.Message.ChannelID, triggeringMessage, uploadPath, uploadName)
	if sendErr != nil && isPayloadTooLarge(sendErr) && strings.HasSuffix(uploadPath, ".flac") {
		opusPath, opusName, terr := transcodeFLACToOpus(uploadPath, outFile)
		if terr != nil {
			cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID,
				"Failed to transcode oversized FLAC to Opus: "+terr.Error(), triggeringMessage)
			return fmt.Errorf("ffmpeg transcode failed: %w", terr)
		}
		defer os.Remove(opusPath)
		sendErr = sendFileReply(cmd.Session, cmd.Message.ChannelID, triggeringMessage, opusPath, opusName)
	}
	if sendErr != nil {
		cmd.Session.ChannelMessageSend(cmd.Message.ChannelID, "Failed to send file: "+sendErr.Error())
		return sendErr
	}
	return nil
}
