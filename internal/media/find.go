package media

import (
	"fmt"
	"net/url"

	"github.com/bwmarrin/discordgo"
)

const DefaultHistoryLimit = 50

func Find(
	session *discordgo.Session,
	msg *discordgo.MessageCreate,
	reqs []Request,
	historyLimit int,
) ([][]Candidate, error) {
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
				results[i] = append(results[i], decodeURL(cand))
				remaining[i]--
				break
			}
			if done(remaining) {
				return true
			}
		}
		return done(remaining)
	}

	if consume(walkMessage(msg.Message)) {
		return results, nil
	}

	if msg.MessageReference != nil {
		reply, err := session.ChannelMessage(msg.ChannelID, msg.MessageReference.MessageID)
		if err == nil && consume(walkMessage(reply)) {
			return results, nil
		}
	}

	if historyLimit > 0 {
		msgs, err := session.ChannelMessages(msg.ChannelID, historyLimit, "", "", "")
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
	if c.URL == "" {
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
