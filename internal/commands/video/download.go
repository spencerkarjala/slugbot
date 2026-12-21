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
	return fmt.Sprintf("`.sim download [YouTube link]` posts a playable MP4. Without a link, it uses the message you replied to or the latest YouTube video in the last %d messages.", media.DefaultHistoryLimit)
}

func (c *DownloadCommand) explicitVideoID() (string, error) {
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || len(args) > 3 || args[0] != ".sim" || args[1] != "download" {
		return "", errors.New(c.Usage())
	}
	if len(args) == 2 {
		return "", nil
	}
	// Discord lets users wrap links in angle brackets to suppress previews.
	link := args[2]
	if strings.HasPrefix(link, "<") && strings.HasSuffix(link, ">") {
		link = link[1 : len(link)-1]
	}
	id := parseVideoID(link)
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
	if id == "" {
		id, err = c.findVideo()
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
	source, err := downloadYouTube(ctx, dir, id)
	if err != nil {
		return err
	}

	output := filepath.Join(dir, id+".mp4")
	upload := func(limit int64) error {
		if err := prepareMP4(ctx, source, output, limit); err != nil {
			return err
		}
		return c.ReplyFile(output, filepath.Base(output))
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

func (c *DownloadCommand) findVideo() (string, error) {
	msg := c.Message
	if ref := msg.MessageReference; ref != nil {
		if id := videoID(msg.ReferencedMessage); id != "" {
			return id, nil
		}
		// Discord can omit the referenced message or send an incomplete embed.
		reply, err := c.Session.ChannelMessage(msg.ChannelID, ref.MessageID)
		if err != nil {
			return "", errors.New("couldn't read the message you replied to")
		}
		if id := videoID(reply); id != "" {
			return id, nil
		}
		return "", errors.New("the message you replied to doesn't contain a YouTube video")
	}

	history, err := c.Session.ChannelMessages(msg.ChannelID, media.DefaultHistoryLimit, msg.ID, "", "")
	if err != nil {
		return "", errors.New("couldn't read this channel's history")
	}
	for _, m := range history {
		if id := videoID(m); id != "" {
			return id, nil
		}
	}
	return "", fmt.Errorf("no YouTube video found in the last %d messages. Try replying to one directly", media.DefaultHistoryLimit)
}

var (
	links     = regexp.MustCompile(`(?i)\bhttps?://[^\s<>"|)\]]+`)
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
