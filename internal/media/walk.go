package media

import "github.com/bwmarrin/discordgo"

func walkMessage(msg *discordgo.Message) []Candidate {
	if msg == nil {
		return nil
	}
	var out []Candidate
	for _, att := range msg.Attachments {
		if att == nil || att.URL == "" {
			continue
		}
		out = append(out, Candidate{
			Kind:     Classify(att.URL, att.ContentType, att.Filename),
			URL:      att.URL,
			MIME:     att.ContentType,
			Filename: att.Filename,
			Source:   SourceAttachment,
		})
	}
	for _, embed := range msg.Embeds {
		out = append(out, candidatesFromEmbed(embed)...)
	}
	for _, component := range msg.Components {
		out = append(out, candidatesFromComponent(component)...)
	}
	return out
}

func candidatesFromEmbed(embed *discordgo.MessageEmbed) []Candidate {
	if embed == nil {
		return nil
	}
	var out []Candidate
	add := func(u string) {
		if u == "" {
			return
		}
		out = append(out, Candidate{
			Kind:   Classify(u, "", ""),
			URL:    u,
			Source: SourceEmbed,
		})
	}
	if embed.Image != nil {
		add(embed.Image.URL)
	}
	if embed.Video != nil {
		add(embed.Video.URL)
	}
	if embed.Thumbnail != nil {
		add(embed.Thumbnail.ProxyURL)
		add(embed.Thumbnail.URL)
	}
	add(embed.URL)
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
