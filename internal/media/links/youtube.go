// Package links handles external video URLs independently of Discord.
package links

import (
	"context"
	"errors"
	"net/url"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"

	"slugbot/internal/io/slog"
)

type Clip struct {
	Start, End time.Duration
}

func Seconds(d time.Duration) string {
	return strconv.FormatFloat(d.Seconds(), 'f', -1, 64)
}

var (
	urlPattern = regexp.MustCompile(`(?i)\b(?:[a-z]+://|[\w.-]+\.[a-z]+/)[^\s<>"|)\]]+`)
	youtubeID  = regexp.MustCompile(`^[A-Za-z0-9_-]{11}$`)
)

// URLs extracts links from plain text and Discord markdown.
func URLs(text string) []string {
	raw := urlPattern.FindAllString(text, -1)
	for i, link := range raw {
		raw[i] = strings.TrimRight(link, ".,!?;:*`")
	}
	return raw
}

func Parse(link string) *url.URL {
	if strings.HasPrefix(link, "<") && strings.HasSuffix(link, ">") {
		link = link[1 : len(link)-1]
	}
	if !strings.Contains(link, "://") {
		link = "https://" + link
	}
	u, err := url.Parse(link)
	if err != nil || u.User != nil || u.Hostname() == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return nil
	}
	return u
}

// YouTubeID discards playlist, tracking and playback parameters.
func YouTubeID(u *url.URL) string {
	if u == nil {
		return ""
	}
	var id string
	path := strings.Trim(u.Path, "/")
	switch strings.ToLower(u.Hostname()) {
	case "youtu.be", "www.youtu.be":
		id = path
	case "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "www.youtube-nocookie.com", "youtube-nocookie.com":
		kind, value, _ := strings.Cut(path, "/")
		switch kind {
		case "watch":
			id = u.Query().Get("v")
		case "shorts", "embed", "live", "v":
			id = value
		}
	}
	if !youtubeID.MatchString(id) {
		return ""
	}
	return id
}

// DownloadYouTube writes one video or section into the caller's temporary directory.
func DownloadYouTube(ctx context.Context, dir, id string, clip *Clip) (string, error) {
	if !youtubeID.MatchString(id) {
		return "", errors.New("invalid YouTube ID")
	}
	args := []string{
		"--ignore-config", "--js-runtimes", "node", "--no-playlist",
		"--abort-on-unavailable-fragments", "-S", "res:720,vcodec:h264,acodec:aac",
		"--no-simulate", "--print", "after_move:filepath", "-o", "source.%(ext)s",
	}
	if clip == nil {
		args = append(args, "--match-filters", "!is_live & duration <= 1200", "--max-filesize", "200M")
	} else {
		if clip.End-clip.Start > 20*time.Minute {
			return "", errors.New("YouTube clips are limited to 20 minutes")
		}
		// Limit the section, not the source video. Force keyframes so the clip
		// starts at the requested time even between source keyframes.
		args = append(args, "--match-filters", "!is_live & duration > "+Seconds(clip.Start),
			"--download-sections", "*"+Seconds(clip.Start)+"-"+Seconds(clip.End), "--force-keyframes-at-cuts")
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
