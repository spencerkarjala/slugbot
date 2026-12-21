package video

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/commands"
	"slugbot/internal/discord"
	"slugbot/internal/media"
)

type DownloadCommand struct {
	commands.Command
}

func (c *DownloadCommand) Usage() string {
	return "Usage: `.sim download [url]`"
}

func (c *DownloadCommand) explicitVideoID() (string, error) {
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || len(args) > 3 || args[0] != ".sim" || args[1] != "download" {
		return "", errors.New(c.Usage())
	}
	if len(args) == 2 {
		return "", nil
	}
	id := parseVideoID(unwrapLink(args[2]))
	if id == "" {
		return "", errors.New(c.Usage())
	}
	return id, nil
}

func (c *DownloadCommand) Validate() error {
	_, err := c.explicitVideoID()
	return err
}

func (c *DownloadCommand) Apply() error {
	id, err := c.explicitVideoID()
	if err != nil {
		return c.Reply(err.Error())
	}
	return sendVideo(&c.Command, videoSource{youtubeID: id}, nil)
}

type videoSource struct {
	youtubeID string
	url       string
}

func sendVideo(c *commands.Command, src videoSource, clip *clipRange) error {
	if src == (videoSource{}) {
		var err error
		src, err = findVideo(c, clip == nil)
		if err != nil {
			return err
		}
	}

	dir, err := os.MkdirTemp("", "sim-download-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	name := "snip.mp4"
	if clip == nil {
		name = src.youtubeID + ".mp4"
	}
	var source string
	if src.youtubeID != "" {
		source, err = downloadYouTube(ctx, dir, src.youtubeID, clip)
		clip = nil // yt-dlp has already cut the requested section.
	} else {
		source = filepath.Join(dir, "source")
		err = downloadVideoFile(ctx, src.url, source)
	}
	if err != nil {
		return err
	}

	output := filepath.Join(dir, name)
	upload := func(limit int64) error {
		if err := prepareMP4(ctx, source, output, limit, clip); err != nil {
			return err
		}
		return c.ReplyFile(output, name)
	}
	limit := discord.UploadLimitBytes(c.Session, c.Message.GuildID)
	err = upload(limit)
	// The actual channel limit can be lower than the guild tier suggests.
	const fallbackLimit = 10 << 20
	var restErr *discordgo.RESTError
	if limit > fallbackLimit && errors.As(err, &restErr) && restErr.Response != nil && restErr.Response.StatusCode == http.StatusRequestEntityTooLarge {
		return upload(fallbackLimit)
	}
	return err
}

func findVideo(c *commands.Command, youtubeOnly bool) (videoSource, error) {
	msg := c.Message
	label := "video"
	if youtubeOnly {
		label = "YouTube video"
	} else if src := messageVideo(msg.Message, false); src != (videoSource{}) {
		return src, nil
	}
	if ref := msg.MessageReference; ref != nil {
		if src := messageVideo(msg.ReferencedMessage, youtubeOnly); src != (videoSource{}) {
			return src, nil
		}
		// Discord can omit the referenced message or send an incomplete embed.
		reply, err := c.Session.ChannelMessage(msg.ChannelID, ref.MessageID)
		if err != nil {
			return videoSource{}, errors.New("couldn't read the message you replied to")
		}
		if src := messageVideo(reply, youtubeOnly); src != (videoSource{}) {
			return src, nil
		}
		return videoSource{}, fmt.Errorf("the message you replied to doesn't contain a %s", label)
	}

	history, err := c.Session.ChannelMessages(msg.ChannelID, media.DefaultHistoryLimit, msg.ID, "", "")
	if err != nil {
		return videoSource{}, errors.New("couldn't read this channel's history")
	}
	for _, m := range history {
		if src := messageVideo(m, youtubeOnly); src != (videoSource{}) {
			return src, nil
		}
	}
	return videoSource{}, fmt.Errorf("no %s found in the last %d messages", label, media.DefaultHistoryLimit)
}

func unwrapLink(link string) string {
	// Discord lets users wrap links in angle brackets to suppress previews.
	if strings.HasPrefix(link, "<") && strings.HasSuffix(link, ">") {
		return link[1 : len(link)-1]
	}
	return link
}

var (
	links     = regexp.MustCompile(`(?i)\b(?:[a-z]+://|[\w.-]+\.[a-z]+/)[^\s<>"|)\]]+`)
	youtubeID = regexp.MustCompile(`^[A-Za-z0-9_-]{11}$`)
)

func videoID(m *discordgo.Message) string {
	if m == nil {
		return ""
	}
	for _, link := range links.FindAllString(m.Content, -1) {
		if id := parseVideoID(strings.TrimRight(link, ".,!?;:*`")); id != "" {
			return id
		}
	}
	for _, embed := range m.Embeds {
		if embed == nil {
			continue
		}
		if id := parseVideoID(embed.URL); id != "" {
			return id
		}
		if embed.Video != nil {
			if id := parseVideoID(embed.Video.URL); id != "" {
				return id
			}
		}
	}
	return ""
}

// Only the ID is passed on. Drop playlist, tracking and playback parameters.
func parseVideoID(link string) string {
	if !strings.Contains(link, "://") {
		link = "https://" + link
	}
	u, err := url.Parse(link)
	if err != nil || (u.Scheme != "https" && u.Scheme != "http") || u.User != nil {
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
