package video

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	modelexec "slugbot/internal/exec"
)

const (
	h3Project = "./pyproject/minimax-h3"
	h3Prefix  = "__SLUGBOT_H3_RESPONSE__"
)

var h3Worker = modelexec.NewPythonWorker[string]("MiniMax H3", h3Prefix, modelexec.PythonWorkerCommand)

type MiniMaxCommand struct {
	commands.Command
	traits.Promptable
}

type h3Request struct {
	Prompt       string `json:"prompt"`
	Length       int    `json:"length"`
	Width        int    `json:"width"`
	Height       int    `json:"height"`
	Steps        int    `json:"steps"`
	Seed         int64  `json:"seed"`
	ProgressFile string `json:"progress_file,omitempty"`
	Output       string `json:"output"`
}

func (c *MiniMaxCommand) SetContext(ctx commands.Command) {
	c.Command.SetContext(ctx)
	if c.Message != nil && c.Message.Message != nil {
		c.SetPrompt(strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(c.Message.Content), ".svideo")))
	}
}

func (c *MiniMaxCommand) Usage() string {
	return "Usage: `.svideo [flags] <prompt>`\n" +
		"MiniMax H3 generates a silent 24 fps MP4 from text only.\n\n" +
		"  -l, --length <seconds>  1–15 (default 5)\n" +
		"  -t, --steps <int>  Sampling steps (default 20, max 10000)\n" +
		"  -S, --seed <int>  Random by default\n" +
		"  --width <int>  --height <int>  Multiples of 32 (default 832×480, up to 1344 per side and 1344×768 pixels total)\n\n" +
		"Example: `.svideo --length 4 --seed 42 a paper boat drifting through a puddle`"
}

func (c *MiniMaxCommand) Validate() error {
	if c.Session == nil || c.Message == nil || c.Message.Message == nil {
		return errors.New("invalid session or message")
	}
	if c.Prompt() == "" {
		return errors.New(c.Usage())
	}
	return nil
}

func parseH3Args(args []string) (h3Request, error) {
	r := h3Request{Length: 5, Width: 832, Height: 480, Steps: 20, Seed: -1}
	var prompt []string
	for i := 0; i < len(args); i++ {
		flag := args[i]
		switch flag {
		case "--length", "-l", "--steps", "-t", "--seed", "-S", "--width", "--height":
		default:
			if strings.HasPrefix(flag, "--") {
				return r, fmt.Errorf("unknown .svideo option %s", flag)
			}
			prompt = append(prompt, flag)
			continue
		}
		i++
		if i == len(args) {
			return r, fmt.Errorf("missing value for %s", flag)
		}
		n, err := strconv.Atoi(args[i])
		if err != nil {
			return r, fmt.Errorf("%s requires a whole number", flag)
		}
		switch flag {
		case "--length", "-l":
			if n < 1 || n > 15 {
				return r, errors.New("--length must be 1–15 seconds")
			}
			r.Length = n
		case "--steps", "-t":
			if n < 1 || n > 10000 {
				return r, errors.New("--steps must be between 1 and 10000")
			}
			r.Steps = n
		case "--seed", "-S":
			if n < -1 {
				return r, errors.New("--seed must be nonnegative or -1 for random")
			}
			r.Seed = int64(n)
		case "--width":
			r.Width = n
		case "--height":
			r.Height = n
		}
	}
	if r.Width < 32 || r.Height < 32 || r.Width%32 != 0 || r.Height%32 != 0 ||
		r.Width > 1344 || r.Height > 1344 || r.Width*r.Height > 1344*768 {
		return r, errors.New("H3 dimensions must be multiples of 32, at most 1344 per side and 1344×768 pixels total")
	}
	r.Prompt = strings.Join(prompt, " ")
	if r.Prompt == "" {
		return r, errors.New("video prompt is empty")
	}
	return r, nil
}

var unsafeVideoName = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)

func (c *MiniMaxCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return err
	}
	args := strings.Fields(c.Prompt())
	if slices.Contains(args, "--help") || slices.Contains(args, "-h") || slices.Contains(args, "--usage") {
		return c.Reply(c.Usage())
	}
	req, err := parseH3Args(args)
	if err != nil {
		return err
	}
	progress, err := c.StartProgress(fmt.Sprintf("Generating %ds of video with MiniMax H3 for `%.200s`…", req.Length, req.Prompt))
	if err != nil {
		return fmt.Errorf("start video progress: %w", err)
	}
	if progress.FilePath != "" {
		defer os.Remove(progress.FilePath)
	}
	defer progress.Stop()
	req.ProgressFile = progress.FilePath
	base := strings.Trim(unsafeVideoName.ReplaceAllString(req.Prompt, "-"), "-")
	req.Output = fmt.Sprintf("svideo-%.100s-%d.mp4", base, time.Now().UnixNano())
	if err := h3Worker.RunModel(h3Project, "fl2va", req, c.ConfirmModelSwitch); err != nil {
		return fmt.Errorf("video generation failed: %w", err)
	}
	dir, err := os.MkdirTemp("", "svideo-upload-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	return uploadMP4(ctx, &c.Command, filepath.Join(h3Project, req.Output), filepath.Join(dir, req.Output), req.Output, nil)
}
