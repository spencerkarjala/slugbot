package helpers

import (
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/bwmarrin/discordgo"
)

func IsImageAttachment(attachment discordgo.MessageAttachment) bool {
	return strings.HasPrefix(attachment.ContentType, "image/")
}

func GetEmbedImageURL(embed *discordgo.MessageEmbed) string {
	if embed.Image != nil && embed.Image.URL != "" {
		return embed.Image.URL
	}
	if embed.Video != nil && embed.Video.URL != "" {
		return embed.Video.URL
	}

	// for thumbnails, it seems thumbnail.proxy_url > thumbnail.url > url for ease-of-use
	if embed.Type == "image" && embed.Thumbnail != nil && embed.Thumbnail.ProxyURL != "" {
		return embed.Thumbnail.ProxyURL
	}
	if embed.Type == "image" && embed.Thumbnail != nil && embed.Thumbnail.URL != "" {
		return embed.Thumbnail.URL
	}
	if embed.Type == "image" && embed.URL != "" {
		return embed.URL
	}
	return ""
}

func TraverseComponentTreeForImage(component discordgo.MessageComponent) string {
	if component == nil {
		return ""
	}
	switch concreteComponent := component.(type) {
	case *discordgo.Container:
		for _, childComponent := range concreteComponent.Components {
			if imageURL := TraverseComponentTreeForImage(childComponent); imageURL != "" {
				return imageURL
			}
		}
	case *discordgo.MediaGallery:
		if len(concreteComponent.Items) > 0 {
			return concreteComponent.Items[0].Media.URL
		}
	}
	return ""
}

func GetMessageImageURL(message *discordgo.Message) string {
	for _, attachment := range message.Attachments {
		if IsImageAttachment(*attachment) {
			return attachment.URL
		}
	}
	for _, embed := range message.Embeds {
		if imageURL := GetEmbedImageURL(embed); imageURL != "" {
			return imageURL
		}
	}
	for _, component := range message.Components {
		if imageURL := TraverseComponentTreeForImage(component); imageURL != "" {
			return imageURL
		}
	}
	return ""
}

func IsGifAttachment(attachment discordgo.MessageAttachment) bool {
	if attachment.ContentType == "image/gif" {
		return true
	}
	return strings.HasSuffix(strings.ToLower(attachment.Filename), ".gif")
}

func isGifURL(rawURL string) bool {
	if rawURL == "" {
		return false
	}
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return strings.HasSuffix(strings.ToLower(rawURL), ".gif")
	}
	return strings.HasSuffix(strings.ToLower(parsed.Path), ".gif")
}

func GetGifFromEmbed(embed *discordgo.MessageEmbed) string {
	if embed.Image != nil && isGifURL(embed.Image.URL) {
		return embed.Image.URL
	}
	if embed.Thumbnail != nil {
		if isGifURL(embed.Thumbnail.ProxyURL) {
			return embed.Thumbnail.ProxyURL
		}
		if isGifURL(embed.Thumbnail.URL) {
			return embed.Thumbnail.URL
		}
	}
	if isGifURL(embed.URL) {
		return embed.URL
	}
	return ""
}

func TraverseComponentTreeForGif(component discordgo.MessageComponent) string {
	if component == nil {
		return ""
	}
	switch concreteComponent := component.(type) {
	case *discordgo.Container:
		for _, child := range concreteComponent.Components {
			if u := TraverseComponentTreeForGif(child); u != "" {
				return u
			}
		}
	case *discordgo.MediaGallery:
		for _, item := range concreteComponent.Items {
			if isGifURL(item.Media.URL) {
				return item.Media.URL
			}
		}
	}
	return ""
}

func GetMessageGifURL(message *discordgo.Message) string {
	for _, attachment := range message.Attachments {
		if IsGifAttachment(*attachment) {
			return attachment.URL
		}
	}
	for _, embed := range message.Embeds {
		if u := GetGifFromEmbed(embed); u != "" {
			return u
		}
	}
	for _, component := range message.Components {
		if u := TraverseComponentTreeForGif(component); u != "" {
			return u
		}
	}
	return ""
}

func GetGifFromReferencedMessage(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	if message.MessageReference == nil {
		return "", fmt.Errorf("message is not a reply")
	}
	replyMessage, err := session.ChannelMessage(message.ChannelID, message.MessageReference.MessageID)
	if err != nil {
		return "", fmt.Errorf("failed to fetch message that was replied to")
	}
	if u := GetMessageGifURL(replyMessage); u != "" {
		return url.QueryUnescape(u)
	}
	return "", fmt.Errorf("no gif found in message that was replied to")
}

func GetGifFromRecentChatHistory(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	messages, err := session.ChannelMessages(message.ChannelID, 50, "", "", "")
	if err != nil {
		return "", fmt.Errorf("failed to search recent messages for gifs")
	}
	for _, msg := range messages {
		if u := GetMessageGifURL(msg); u != "" {
			return u, nil
		}
	}
	return "", fmt.Errorf("no gif found in recent chat history")
}

func GetGifReference(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	if message.Author.Bot {
		return "", fmt.Errorf("no gif found")
	}
	if message.MessageReference != nil {
		return GetGifFromReferencedMessage(session, message)
	}
	if u, err := GetGifFromRecentChatHistory(session, message); err == nil {
		return url.QueryUnescape(u)
	}
	return "", fmt.Errorf("no gif found in recent chat history")
}

func PrepareGifFiles(session *discordgo.Session, msg *discordgo.MessageCreate) (inputPath string, outputPath string, cleanup func(), err error) {
	gifURL, err := GetGifReference(session, msg)
	if err != nil {
		return "", "", nil, fmt.Errorf("error getting gif reference: %w", err)
	}

	tmpIn, err := DownloadImage(gifURL)
	if err != nil {
		return "", "", nil, fmt.Errorf("error downloading gif: %w", err)
	}

	tmpOut, err := os.CreateTemp("", "out-*.gif")
	if err != nil {
		os.Remove(tmpIn)
		return "", "", nil, fmt.Errorf("error creating output file: %w", err)
	}
	tmpOut.Close()

	cleanup = func() {
		os.Remove(tmpIn)
		os.Remove(tmpOut.Name())
	}
	return tmpIn, tmpOut.Name(), cleanup, nil
}

func GetImageFromReferencedMessage(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	if message.MessageReference == nil {
		return "", fmt.Errorf("message is not a reply")
	}

	replyMessage, err := session.ChannelMessage(message.ChannelID, message.MessageReference.MessageID)
	if err != nil {
		return "", fmt.Errorf("failed to fetch message that was replied to")
	}

	if imageURL := GetMessageImageURL(replyMessage); imageURL != "" {
		return url.QueryUnescape(imageURL)
	}

	return "", fmt.Errorf("no image attachment found in message that was replied to")
}

func GetImageFromRecentChatHistory(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	messages, err := session.ChannelMessages(message.ChannelID, 50, "", "", "")
	if err != nil {
		return "", fmt.Errorf("failed to search recent messages for images")
	}

	for _, msg := range messages {
		if imageURL := GetMessageImageURL(msg); imageURL != "" {
			return imageURL, nil
		}
	}

	return "", fmt.Errorf("no image found in recent chat history")
}
func GetImageReference(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	if message.Author.Bot {
		return "", fmt.Errorf("no image found")
	}

	// If message is a reply, get the image from the message being replied to
	if message.MessageReference != nil {
		return GetImageFromReferencedMessage(session, message)
	}

	// Otherwise, get it from the recent chat history
	if imageURL, err := GetImageFromRecentChatHistory(session, message); err == nil {
		return url.QueryUnescape(imageURL)
	}

	return "", fmt.Errorf("couldn't any images in recent chat history")
}

func UploadImage(session *discordgo.Session, channelID, filename string) error {
	file, err := os.Open(filename)
	if err != nil {
		return fmt.Errorf("failed to open file for uploading: %w", err)
	}
	defer file.Close()

	uploadName := "processed" + filepath.Ext(filename)
	_, err = session.ChannelFileSend(channelID, uploadName, file)
	if err != nil {
		return fmt.Errorf("failed to send file to discord: %w", err)
	}

	return nil
}
