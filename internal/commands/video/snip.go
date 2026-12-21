package video

import (
	"errors"
	"regexp"
	"strings"
	"time"

	"slugbot/internal/commands"
	"slugbot/internal/media"
	"slugbot/internal/media/links"
)

type SnipCommand struct {
	commands.Command
}

func (c *SnipCommand) Usage() string {
	return "Usage: `.sim snip <start> <end> [url]`"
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

func (c *SnipCommand) parse() (links.Clip, error) {
	args := strings.Fields(c.Message.Content)
	var clip links.Clip
	usage := errors.New(c.Usage())
	if len(args) < 4 || len(args) > 5 || args[0] != ".sim" || args[1] != "snip" {
		return clip, usage
	}
	args = args[2:]
	if len(args) == 3 {
		link := args[2]
		if !timestamp.MatchString(args[0]) {
			link, args = args[0], args[1:]
		}
		if media.VideoLink(link).Kind == media.KindUnknown {
			return clip, usage
		}
	}
	start, err := parseTimestamp(args[0])
	if err != nil {
		return clip, usage
	}
	end, err := parseTimestamp(args[1])
	if err != nil || end <= start {
		return clip, usage
	}
	return links.Clip{Start: start, End: end}, nil
}

func (c *SnipCommand) Validate() error {
	_, err := c.parse()
	return err
}

func (c *SnipCommand) Apply() error {
	clip, err := c.parse()
	if err != nil {
		return c.Reply(err.Error())
	}
	return sendVideo(&c.Command, &clip)
}
