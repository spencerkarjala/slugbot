package video

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/commands"
	"slugbot/internal/discord"
	"slugbot/internal/media"
	"slugbot/internal/media/links"
)

type DownloadCommand struct {
	commands.Command
}

func (c *DownloadCommand) Usage() string {
	return "Usage: `.sim download [url]`"
}

func (c *DownloadCommand) Validate() error {
	args := strings.Fields(c.Message.Content)
	if len(args) < 2 || len(args) > 3 || args[0] != ".sim" || args[1] != "download" ||
		(len(args) == 3 && media.VideoLink(args[2]).Kind != media.KindYouTube) {
		return errors.New(c.Usage())
	}
	return nil
}

func (c *DownloadCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return c.Reply(err.Error())
	}
	return sendVideo(&c.Command, nil)
}

func findVideo(c *commands.Command, youtubeOnly bool) (media.Candidate, error) {
	kinds := []media.Kind{media.KindYouTube}
	if !youtubeOnly {
		kinds = append(kinds, media.KindVideo, media.KindVideoLink)
	}
	req := media.Request{Kinds: kinds, Count: 1}
	found, err := media.Find(c.Session, c.Message, []media.Request{req}, media.DefaultHistoryLimit)
	if err != nil {
		return media.Candidate{}, err
	}
	return found[0][0], nil
}

func sendVideo(c *commands.Command, clip *links.Clip) error {
	src, err := findVideo(c, clip == nil)
	if err != nil {
		return err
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
		name = src.YouTubeID + ".mp4"
	}
	var source string
	if src.Kind == media.KindYouTube {
		source, err = links.DownloadYouTube(ctx, dir, src.YouTubeID, clip)
		clip = nil // yt-dlp has already cut the requested section.
	} else {
		var cleanup func()
		source, cleanup, err = media.DownloadContext(ctx, src, 200<<20)
		if err == nil {
			defer cleanup()
		}
	}
	if err != nil {
		return err
	}

	output := filepath.Join(dir, name)
	return uploadMP4(ctx, c, source, output, name, clip)
}

func uploadMP4(ctx context.Context, c *commands.Command, source, output, name string, clip *links.Clip) error {
	upload := func(limit int64) error {
		if err := prepareMP4(ctx, source, output, limit, clip); err != nil {
			return err
		}
		return c.ReplyFile(output, name)
	}
	limit := discord.UploadLimitBytes(c.Session, c.Message.GuildID)
	err := upload(limit)
	// The actual channel limit can be lower than the guild tier suggests.
	const fallbackLimit = 10 << 20
	var restErr *discordgo.RESTError
	if limit > fallbackLimit && errors.As(err, &restErr) && restErr.Response != nil && restErr.Response.StatusCode == http.StatusRequestEntityTooLarge {
		return upload(fallbackLimit)
	}
	return err
}
