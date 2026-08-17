package audio

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	"slugbot/internal/discord"
	"slugbot/internal/io/slog"

	"github.com/bwmarrin/discordgo"
)

// Codi2Command is an experimental, single-file CoDiCodec mangler. Unlike .scodi
// (which merges two files), .scodi2 encodes ONE file and decodes it back through
// a deliberately-broken decode path selected by a version token (v1..v4). It
// runs against a duplicate codec project so the upstream package can be forked
// without touching the working .scodi setup.
type Codi2Command struct {
	commands.Command
	traits.Promptable
}

const codi2ProjectDir = "./pyproject/codicodec2"

// codi2AllowedFlags whitelists the params we forward to manipulate2.py, so a
// message can't smuggle arbitrary argv into the subprocess.
var codi2AllowedFlags = map[string]bool{
	"--gain":      true, // v1
	"--tp_start":  true, // v2
	"--tp_end":    true, // v2
	"--tp_period": true, // v2
	"--drive":     true, // v3
	"--scramble":  true, // v4
	"--blend":     true, // v4
	"--seed":      true, // v4
	"--shift":     true, // v4
}

func (c *Codi2Command) Usage() string {
	return "Usage: `.scodi2 <v1|v2|v3|v4> [flags]` (reply to / attach a .wav/.mp3/.flac)\n" +
		"```\n" +
		"v1 feedback     --gain α          past_spec multiplier (>1 self-excite, <1 forget)\n" +
		"v2 hallucinate  --tp_start s --tp_end e [--tp_period N]   ramp/oscillate decoder noise\n" +
		"v3 drive        --drive G         latent gain into the tanh bottleneck\n" +
		"v4 fsq          --scramble S [--blend β] [--seed N] [--shift N]   random code remap + dry/wet morph\n" +
		"```"
}

func (c *Codi2Command) Validate() error {
	if c.Session == nil {
		return fmt.Errorf("invalid session reference")
	}
	if c.Message == nil {
		return fmt.Errorf("invalid message reference")
	}
	return nil
}

// parseCodi2Args splits the message into a version token and a whitelisted set
// of flag/value pairs forwarded to manipulate2.py.
func parseCodi2Args(fields []string) (version string, pyFlags []string, err error) {
	if len(fields) < 2 {
		return "", nil, fmt.Errorf("missing version (use v1, v2, v3, or v4)")
	}
	version = fields[1]
	switch version {
	case "v1", "v2", "v3", "v4":
	default:
		return "", nil, fmt.Errorf("unknown version %q (use v1, v2, v3, or v4)", version)
	}
	rest := fields[2:]
	for i := 0; i < len(rest); i++ {
		flag := rest[i]
		if !codi2AllowedFlags[flag] {
			return "", nil, fmt.Errorf("unknown flag or argument %q", flag)
		}
		if i+1 >= len(rest) {
			return "", nil, fmt.Errorf("missing value for %s", flag)
		}
		pyFlags = append(pyFlags, flag, rest[i+1])
		i++
	}
	return version, pyFlags, nil
}

// collectWavURL finds a single audio file: the replied-to message, then this
// message's own attachments, then the most recent audio in channel history.
func (c *Codi2Command) collectWavURL() (string, error) {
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

func (cmd *Codi2Command) Apply() error {
	if err := cmd.Validate(); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	triggeringMessage := &discordgo.MessageReference{
		MessageID: cmd.Message.ID,
		ChannelID: cmd.Message.ChannelID,
	}

	version, pyFlags, err := parseCodi2Args(strings.Fields(cmd.Message.Content))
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
	progressFile := fp.FilePath

	url, err := cmd.collectWavURL()
	if err != nil {
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	if updateErr := fp.Message.Update(fmt.Sprintf("Mangling `%s` (%s)…", filenameFromURL(url), version)); updateErr != nil {
		slog.Warn("failed to update poll message: ", updateErr)
	}

	path, err := downloadAudioFile(url)
	if err != nil {
		return fmt.Errorf("failed to download audio file: %w", err)
	}
	defer os.Remove(path)

	timestamp := time.Now().Unix()
	outFile := fmt.Sprintf("scodi2-%s-%d.flac", version, timestamp)

	cmdArgs := append([]string{
		"run", "manipulate2.py",
		"--mode", version,
		"--input", path,
		"--output", outFile,
		"--progress_file", progressFile,
	}, pyFlags...)

	slog.Info("invoking codi2: uv run manipulate2.py --mode ", version, " --input ", path, " --output ", outFile)

	command := exec.Command("uv", cmdArgs...)
	command.Stdout = os.Stdout
	command.Stderr = os.Stderr
	command.Dir = codi2ProjectDir

	if err := command.Run(); err != nil {
		err = fmt.Errorf("error during codi2 %s generation: %w", version, err)
		if stopErr := fp.Stop(); stopErr != nil {
			err = fmt.Errorf("%w; during handling, another error occurred: %w", err, stopErr)
		}
		slog.Error(err.Error())
		cmd.Session.ChannelMessageSendReply(cmd.Message.ChannelID, err.Error(), triggeringMessage)
		return err
	}

	uploadPath := codi2ProjectDir + "/" + outFile
	uploadName := outFile
	defer os.Remove(uploadPath)

	// Same upload handling as .saudio3: proactively transcode an oversized FLAC
	// to Opus 128k, and if Discord still rejects it with 413 (the tier guess can
	// be too generous), transcode and retry once.
	limit := discord.UploadLimitBytes(cmd.Session, cmd.Message.GuildID)
	if stat, statErr := os.Stat(uploadPath); statErr == nil && stat.Size() > limit {
		slog.Info(fmt.Sprintf(
			"FLAC %.2f MB exceeds upload limit %.2f MB; transcoding to Opus 128k",
			float64(stat.Size())/1024/1024, float64(limit)/1024/1024,
		))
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
		slog.Info("Discord returned 413 for FLAC upload; transcoding to Opus 128k and retrying")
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
