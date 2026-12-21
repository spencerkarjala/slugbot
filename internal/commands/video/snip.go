package video

import (
	"errors"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

type SnipCommand struct {
	commands.Command
}

func (c *SnipCommand) Usage() string {
	return "Usage: `.sim snip <start> <end> [url]`"
}

type clipRange struct {
	start, end time.Duration
}

var timestamp = regexp.MustCompile(`^[0-9]+(:[0-5]?[0-9]){0,2}(\.[0-9]{1,6})?$`)

func parseTimestamp(s string) (time.Duration, error) {
	if !timestamp.MatchString(s) {
		return 0, errors.New("invalid timestamp")
	}
	parts := strings.Split(s, ":")
	units := []string{"h", "m", "s"}[3-len(parts):]
	for i := range parts {
		parts[i] += units[i]
	}
	return time.ParseDuration(strings.Join(parts, ""))
}

func seconds(d time.Duration) string {
	return strconv.FormatFloat(d.Seconds(), 'f', -1, 64)
}

func (c *SnipCommand) parse() (clipRange, videoSource, error) {
	args := strings.Fields(c.Message.Content)
	var clip clipRange
	var src videoSource
	usage := errors.New(c.Usage())
	if len(args) < 4 || len(args) > 5 || args[0] != ".sim" || args[1] != "snip" {
		return clip, src, usage
	}
	args = args[2:]
	if len(args) == 3 {
		link := unwrapLink(args[2])
		if !timestamp.MatchString(args[0]) {
			link, args = unwrapLink(args[0]), args[1:]
		}
		if id := parseVideoID(link); id != "" {
			src.youtubeID = id
		} else if raw := directVideoURL(link); raw != "" {
			src.url = raw
		} else {
			return clip, src, usage
		}
	}
	start, err := parseTimestamp(args[0])
	if err != nil {
		return clip, src, usage
	}
	end, err := parseTimestamp(args[1])
	if err != nil || end <= start {
		return clip, src, usage
	}
	return clipRange{start, end}, src, nil
}

func (c *SnipCommand) Validate() error {
	_, _, err := c.parse()
	return err
}

func (c *SnipCommand) Apply() error {
	clip, src, err := c.parse()
	if err != nil {
		return c.Reply(err.Error())
	}
	return sendVideo(&c.Command, src, &clip)
}

func messageVideo(m *discordgo.Message, youtubeOnly bool) videoSource {
	if id := videoID(m); id != "" || youtubeOnly || m == nil {
		return videoSource{youtubeID: id}
	}
	if raw := media.VideoURL(m); raw != "" {
		return videoSource{url: raw}
	}
	for _, link := range links.FindAllString(m.Content, -1) {
		if raw := directVideoURL(strings.TrimRight(link, ".,!?;:*`")); raw != "" {
			return videoSource{url: raw}
		}
	}
	return videoSource{}
}
