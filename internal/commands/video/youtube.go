package video

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"slugbot/internal/io/slog"
)

func downloadYouTube(ctx context.Context, dir, id string, clip *clipRange) (string, error) {
	args := []string{
		"--ignore-config", "--js-runtimes", "node", "--no-playlist",
		"--abort-on-unavailable-fragments", "-S", "res:720,vcodec:h264,acodec:aac",
		"--no-simulate", "--print", "after_move:filepath", "-o", "source.%(ext)s",
	}
	if clip == nil {
		args = append(args, "--match-filters", "!is_live & duration <= 1200", "--max-filesize", "200M")
	} else {
		if clip.end-clip.start > 20*time.Minute {
			return "", errors.New("YouTube clips are limited to 20 minutes")
		}
		// Limit the section, not the source video. Force keyframes so the clip
		// starts at the requested time even between source keyframes.
		args = append(args, "--match-filters", "!is_live & duration > "+seconds(clip.start),
			"--download-sections", "*"+seconds(clip.start)+"-"+seconds(clip.end), "--force-keyframes-at-cuts")
	}
	args = append(args, "--", "https://www.youtube.com/watch?v="+id)
	cmd := exec.CommandContext(ctx, "yt-dlp", args...)
	cmd.Dir = dir
	out, err := cmd.Output()
	if err != nil {
		if ctx.Err() != nil {
			return "", errors.New("the YouTube download timed out")
		}
		if errors.Is(err, exec.ErrNotFound) {
			return "", errors.New("yt-dlp isn't installed on the bot")
		}
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			slog.Warn("yt-dlp: ", string(exit.Stderr))
		}
		return "", errors.New("couldn't download that YouTube video. Try a public, non-live video")
	}
	// yt-dlp exits successfully without a file when a filter skips the video.
	path := strings.TrimSpace(string(out))
	if _, err := os.Stat(path); err != nil {
		if clip != nil {
			return "", errors.New("video is live or the start time is outside the video")
		}
		return "", errors.New("try a non-live video up to 20 minutes long and under 200 MiB")
	}
	return path, nil
}

type videoInfo struct {
	Format struct {
		Duration float64 `json:"duration,string"`
		Size     int64   `json:"size,string"`
	}
	Streams []struct {
		Codec       string `json:"codec_name"`
		PixelFormat string `json:"pix_fmt"`
	}
}

func prepareMP4(ctx context.Context, source, output string, limit int64, clip *clipRange) error {
	// Treat downloads as local media files. Never follow references in playlists.
	input := []string{"-protocol_whitelist", "file", "-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,ogg,avi,flv,mpeg,mpegts"}
	probe := []string{"-v", "error", "-of", "json", "-show_entries", "format=duration,size:stream=codec_name,pix_fmt"}
	probe = append(probe, input...)
	out, err := exec.CommandContext(ctx, "ffprobe", append(probe, source)...).Output()
	if err != nil {
		return fmt.Errorf("couldn't inspect the downloaded video: %w", err)
	}
	var info videoInfo
	if err := json.Unmarshal(out, &info); err != nil || info.Format.Duration <= 0 || info.Format.Size <= 0 {
		return errors.New("couldn't determine video size or duration")
	}

	copyStreams := clip == nil && info.Format.Size <= limit
	for _, stream := range info.Streams {
		if stream.Codec != "aac" && !(stream.Codec == "h264" && stream.PixelFormat == "yuv420p") {
			copyStreams = false
		}
	}
	args := []string{"-nostdin", "-v", "error", "-y", "-abort_on", "empty_output_stream"}
	duration := info.Format.Duration
	if clip != nil {
		if clip.start.Seconds() >= duration {
			return errors.New("start time is outside the video")
		}
		args = append(args, "-ss", seconds(clip.start))
	}
	args = append(args, input...)
	args = append(args, "-i", source, "-map", "0:v:0", "-map", "0:a:0?")
	if clip != nil {
		duration = min(duration, clip.end.Seconds()) - clip.start.Seconds()
		args = append(args, "-t", seconds(clip.end-clip.start))
	}
	if copyStreams {
		args = append(args, "-c", "copy")
	} else {
		// Reserve 10% for the container and bitrate variance, plus 96 kb/s for audio.
		kbps := min(2500, int(float64(limit)*8*0.9/duration/1000)-96)
		if kbps < 100 {
			return errors.New("that video is too long to fit in a Discord upload")
		}
		size := 1280
		if kbps < 500 {
			size = 640
		}
		args = append(args, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
			"-vf", fmt.Sprintf("scale='min(%d,iw)':'min(%d,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2", size, size),
			"-crf", "22", "-maxrate", fmt.Sprintf("%dk", kbps), "-bufsize", fmt.Sprintf("%dk", 2*kbps),
			"-c:a", "aac", "-b:a", "96k")
	}
	args = append(args, "-movflags", "+faststart", output)
	if err := exec.CommandContext(ctx, "ffmpeg", args...).Run(); err != nil {
		return fmt.Errorf("couldn't prepare the MP4: %w", err)
	}
	file, err := os.Stat(output)
	if err != nil {
		return err
	}
	if file.Size() > limit {
		return errors.New("the video is too large to upload to Discord")
	}
	return nil
}
