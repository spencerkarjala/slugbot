package media

import (
	"fmt"
	"net/url"
	"slices"
	"strings"

	"github.com/bwmarrin/discordgo"
)

const DefaultHistoryLimit = 50

func Find(
	session *discordgo.Session,
	msg *discordgo.MessageCreate,
	reqs []Request,
	historyLimit int,
) ([][]Candidate, error) {
	return find(session, msg, reqs, historyLimit, false)
}

func find(session *discordgo.Session, msg *discordgo.MessageCreate, reqs []Request, historyLimit int, bindReply bool) ([][]Candidate, error) {
	if msg == nil || msg.Message == nil {
		return nil, fmt.Errorf("nil message")
	}
	if msg.Author != nil && msg.Author.Bot {
		return nil, fmt.Errorf("ignoring bot message")
	}

	results := make([][]Candidate, len(reqs))
	remaining := make([]int, len(reqs))
	for i, r := range reqs {
		remaining[i] = r.Count
	}

	consume := func(candidates []Candidate) bool {
		for _, cand := range candidates {
			if cand.Kind == KindUnknown {
				continue
			}
			for i, r := range reqs {
				if remaining[i] == 0 {
					continue
				}
				if !kindsContain(r.Kinds, cand.Kind) {
					continue
				}
				cand = decodeURL(cand)
				if r.accept != nil && !r.accept(cand) {
					continue
				}
				results[i] = append(results[i], cand)
				remaining[i]--
				break
			}
			if done(remaining) {
				return true
			}
		}
		return done(remaining)
	}

	replyOnly := bindReply && msg.MessageReference != nil
	if !replyOnly && consume(walkMessage(msg.Message)) {
		return results, nil
	}

	if msg.MessageReference != nil {
		before := slices.Clone(remaining)
		if consume(walkMessage(msg.ReferencedMessage)) {
			return results, nil
		}
		// A reply can arrive before Discord finishes populating its embed.
		if slices.Equal(before, remaining) {
			reply, err := session.ChannelMessage(msg.ChannelID, msg.MessageReference.MessageID)
			if err == nil && consume(walkMessage(reply)) {
				return results, nil
			}
		}
	}

	if !replyOnly && historyLimit > 0 {
		msgs, err := session.ChannelMessages(msg.ChannelID, historyLimit, msg.ID, "", "")
		if err == nil {
			for _, m := range msgs {
				if m.ID == msg.ID {
					continue
				}
				if consume(walkMessage(m)) {
					return results, nil
				}
			}
		}
	}

	return results, fmt.Errorf("could not satisfy media request: %s", missingSummary(reqs, remaining))
}

// FindImageEditInput keeps an explicit edit reply bound to the referenced
// message. Standalone edits use an attachment or the most recent visual input.
func FindImageEditInput(session *discordgo.Session, msg *discordgo.MessageCreate) (*VideoFile, func(), error) {
	req := Request{Count: 1, Kinds: []Kind{KindImage, KindGif}}
	found, err := find(session, msg, []Request{req}, DefaultHistoryLimit, true)
	if err != nil {
		return nil, nil, err
	}
	return OpenVideoFile(found[0][0])
}

// FindVideoFile applies format restrictions after opening ambiguous image formats.
// A static WebP in history must not hide an older animation from frametime.
func FindVideoFile(session *discordgo.Session, msg *discordgo.MessageCreate, kinds []Kind) (*VideoFile, func(), error) {
	var file *VideoFile
	var cleanup func()
	var openErr error
	req := Request{Count: 1, Kinds: []Kind{KindImage, KindGif, KindVideo}}
	req.accept = func(c Candidate) bool {
		if !kindsContain(kinds, c.Kind) {
			ext := extOf(c.URL, c.Filename)
			if c.Kind != KindImage || !kindsContain(kinds, KindGif) || (ext != ".webp" && ext != ".apng") {
				return false
			}
		}
		file, cleanup, openErr = OpenVideoFile(c)
		if openErr != nil || kindsContain(kinds, file.Kind) {
			return true
		}
		cleanup()
		return false
	}
	if _, err := Find(session, msg, []Request{req}, DefaultHistoryLimit); err != nil {
		return nil, nil, err
	}
	return file, cleanup, openErr
}

func kindsContain(ks []Kind, k Kind) bool {
	for _, x := range ks {
		if x == k {
			return true
		}
	}
	return false
}

func done(remaining []int) bool {
	for _, n := range remaining {
		if n > 0 {
			return false
		}
	}
	return true
}

func decodeURL(c Candidate) Candidate {
	// Signed media URLs must retain their original escapes and literal plus signs.
	if c.URL == "" || strings.HasPrefix(c.URL, "https://") || strings.HasPrefix(c.URL, "http://") {
		return c
	}
	if dec, err := url.QueryUnescape(c.URL); err == nil {
		c.URL = dec
	}
	return c
}

func missingSummary(reqs []Request, remaining []int) string {
	var s string
	for i, r := range reqs {
		if remaining[i] == 0 {
			continue
		}
		if s != "" {
			s += ", "
		}
		s += fmt.Sprintf("need %d more of %v", remaining[i], r.Kinds)
	}
	return s
}
