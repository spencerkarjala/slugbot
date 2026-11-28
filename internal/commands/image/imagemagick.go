package image

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/helpers"
	"slugbot/internal/media"
)

func applyVisual(cmd *commands.Command, operation string, transform func(*media.VideoFile) (*media.FrameData, error), kinds ...media.Kind) error {
	return replyWithVisual(cmd, operation, func(file *media.VideoFile) (string, error) {
		frames, err := transform(file)
		if err != nil || frames == nil {
			return "", err
		}
		return "", file.Encode(*frames)
	}, kinds...)
}

func replyWithVisual(cmd *commands.Command, operation string, edit func(*media.VideoFile) (string, error), kinds ...media.Kind) error {
	if len(kinds) == 0 {
		kinds = []media.Kind{media.KindImage, media.KindGif, media.KindVideo}
	}
	file, cleanup, err := media.FindVideoFile(cmd.Session, cmd.Message, kinds)
	if err != nil {
		return err
	}
	defer cleanup()
	caption, err := edit(file)
	if err != nil {
		return fmt.Errorf("failed to %s media: %w", operation, err)
	}
	return helpers.UploadImage(cmd, file.Output, caption)
}

func runMagick(f *media.VideoFile, env []string, transform ...string) (*media.FrameData, error) {
	input, output := f.Path, f.Output
	var frames *media.FrameData
	var err error
	if f.Kind != media.KindImage {
		frames, err = f.GetData()
		if err != nil {
			return nil, err
		}
		input = filepath.Join(frames.Dir, "frame-*.pam")
		dir := filepath.Join(f.WorkDir, "edited")
		if err = os.MkdirAll(dir, 0700); err != nil {
			return nil, err
		}
		output = filepath.Join(dir, "frame-%08d.pam")
	}
	args := []string{input, "-auto-orient"}
	args = append(args, transform...)
	args = append(args, "+repage")
	if frames != nil {
		args = append(args, "-type", "TrueColorAlpha", "-depth", "8", "-scene", "0", "+adjoin")
	}
	cmd := exec.Command("magick", append(args, output)...)
	cmd.Env = append(cmd.Environ(), env...)
	if log, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("%w\n%s", err, log)
	}
	if frames != nil {
		edited := *frames
		edited.Dir = filepath.Dir(output)
		return &edited, nil
	}
	return nil, nil
}

func animateGPU(f *media.VideoFile, operation, direction, frameArg string) (*media.FrameData, error) {
	data, err := f.GetData()
	if err != nil {
		return nil, err
	}
	edited := *data
	edited.Dir = filepath.Join(f.WorkDir, "edited")
	if err = os.Mkdir(edited.Dir, 0700); err != nil {
		return nil, err
	}
	args := []string{"--input", data.Dir, "--output", edited.Dir, "--direction", direction}
	if frameArg != "" {
		args = append(args, "--frames", frameArg)
	}
	bin := filepath.Join("tools", "sim-gpu", "target", "release", "sim-"+operation)
	if log, err := exec.Command(bin, args...).CombinedOutput(); err != nil {
		return nil, fmt.Errorf("%w: %s", err, log)
	}
	if len(data.Durations) == 1 {
		files, err := filepath.Glob(filepath.Join(edited.Dir, "frame-*.pam"))
		if err != nil {
			return nil, err
		}
		edited.Durations = make([]time.Duration, len(files))
		for i := range edited.Durations {
			edited.Durations[i] = 50 * time.Millisecond
		}
	}
	return &edited, nil
}
