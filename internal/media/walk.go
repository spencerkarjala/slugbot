package media

import (
	"net/url"
	"strings"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/media/links"
)

func walkMessage(msg *discordgo.Message) []Candidate {
	return appendMessage(nil, msg)
}

func appendMessage(out []Candidate, msg *discordgo.Message) []Candidate {
	if msg == nil {
		return out
	}
	var embeds []Candidate
	for _, embed := range msg.Embeds {
		// Keep alternative representations grouped, even across snapshots.
		group := len(out) + len(embeds) + 1
		for _, candidate := range candidatesFromEmbed(embed) {
			candidate.embedGroup = group
			embeds = append(embeds, candidate)
		}
	}
	for _, raw := range links.URLs(msg.Content) {
		if c := VideoLink(raw); c.Kind != KindUnknown {
			out = append(out, c)
		}
	}
	for _, att := range msg.Attachments {
		if att == nil || att.URL == "" {
			continue
		}
		kind := Classify(att.URL, att.ContentType, att.Filename)
		// Discord's IS_ANIMATED attachment flag describes how to present the media.
		const isAnimated discordgo.MessageAttachmentFlags = 1 << 5
		candidate := Candidate{
			Kind:     kind,
			URL:      att.URL,
			MIME:     att.ContentType,
			Filename: att.Filename,
			Source:   SourceAttachment,
		}
		if att.Flags&isAnimated != 0 && (kind == KindVideo || kind == KindImage) {
			candidate.Kind = KindGif
			candidate.videoBackedGIF = kind == KindVideo
		} else if kind == KindVideo {
			for _, embed := range embeds {
				if embed.Kind == KindGif && (embed.URL == att.URL || embed.URL == att.ProxyURL) {
					candidate.Kind = KindGif
					candidate.videoBackedGIF = true
					break
				}
			}
		}
		out = append(out, candidate)
	}
	out = append(out, embeds...)
	for _, component := range msg.Components {
		out = append(out, candidatesFromComponent(component)...)
	}
	// A forward carries its own copy. Never follow a reference into another channel.
	for _, snapshot := range msg.MessageSnapshots {
		out = appendMessage(out, snapshot.Message)
	}
	return out
}

func isTenorURL(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	host := strings.ToLower(u.Hostname())
	return host == "tenor.com" || strings.HasSuffix(host, ".tenor.com")
}

func candidatesFromEmbed(embed *discordgo.MessageEmbed) []Candidate {
	if embed == nil {
		return nil
	}
	// A YouTube player URL is a page, not a downloadable video stream.
	if link := VideoLink(embed.URL); link.Kind == KindYouTube {
		return []Candidate{link}
	}
	if embed.Video != nil {
		if link := VideoLink(embed.Video.URL); link.Kind == KindYouTube {
			return []Candidate{link}
		}
	}
	var out []Candidate
	add := func(u string, fallback Kind) {
		if u == "" {
			return
		}
		kind := Classify(u, "", "")
		if kind == KindUnknown {
			kind = fallback
		}
		out = append(out, Candidate{
			Kind:   kind,
			URL:    u,
			Source: SourceEmbed,
		})
	}
	// Partial Tenor embeds can arrive with a thumbnail but no type or provider.
	// Leave those unresolved so the reply lookup can fetch the complete embed.
	animated := embed.Type == discordgo.EmbedTypeGifv ||
		(embed.Provider != nil && strings.EqualFold(embed.Provider.Name, "Tenor")) ||
		isTenorURL(embed.URL) || (embed.Video != nil && isTenorURL(embed.Video.URL))
	if animated {
		var video string
		if embed.Video != nil {
			video = embed.Video.URL
		}
		if video == "" && Classify(embed.URL, "", "") == KindVideo {
			video = embed.URL
		}
		// Even a .gif poster can contain just one frame.
		if video != "" {
			out = append(out, Candidate{Kind: KindGif, URL: video, Source: SourceEmbed,
				videoBackedGIF: Classify(video, "", "") != KindGif})
		} else if Classify(embed.URL, "", "") == KindGif {
			add(embed.URL, KindGif)
		} else if embed.Image != nil && Classify(embed.Image.URL, "", "") == KindGif {
			add(embed.Image.URL, KindGif)
		}
		// Keep the original video representation available to video-only requests.
		if Classify(video, "", "") == KindVideo {
			add(video, KindVideo)
		}
		if len(out) == 0 && embed.Thumbnail != nil {
			for _, u := range []string{embed.Thumbnail.URL, embed.Thumbnail.ProxyURL} {
				if Classify(u, "", "") == KindGif {
					add(u, KindGif)
					break
				}
			}
		}
		return out
	}
	if embed.Image != nil {
		add(embed.Image.URL, KindImage)
	}
	if embed.Video != nil {
		add(embed.Video.URL, KindVideo)
	}
	fallback := KindUnknown
	if embed.Type == discordgo.EmbedTypeImage {
		fallback = KindImage
	}
	if embed.Thumbnail != nil {
		add(embed.Thumbnail.ProxyURL, fallback)
		add(embed.Thumbnail.URL, fallback)
	}
	add(embed.URL, fallback)
	return out
}

func candidatesFromComponent(component discordgo.MessageComponent) []Candidate {
	if component == nil {
		return nil
	}
	var out []Candidate
	switch c := component.(type) {
	case *discordgo.Container:
		for _, child := range c.Components {
			out = append(out, candidatesFromComponent(child)...)
		}
	case *discordgo.MediaGallery:
		for _, item := range c.Items {
			if item.Media.URL == "" {
				continue
			}
			out = append(out, Candidate{
				Kind:   Classify(item.Media.URL, "", ""),
				URL:    item.Media.URL,
				Source: SourceComponent,
			})
		}
	}
	return out
}

// VideoLink classifies external URLs separately from Discord media. Commands
// opt in to these kinds explicitly, so an ordinary visual edit never runs yt-dlp.
func VideoLink(raw string) Candidate {
	u := links.Parse(raw)
	if u == nil {
		return Candidate{}
	}
	if id := links.YouTubeID(u); id != "" {
		return Candidate{Kind: KindYouTube, Source: SourceLink, URL: u.String(), YouTubeID: id}
	}
	if Classify(u.String(), "", "") == KindVideo {
		return Candidate{Kind: KindVideoLink, Source: SourceLink, URL: u.String()}
	}
	return Candidate{}
}
