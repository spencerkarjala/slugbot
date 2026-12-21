package helpers

import (
	"path/filepath"

	"github.com/bwmarrin/discordgo"

	"slugbot/internal/commands"
	"slugbot/internal/media"
)

func visualReference(session *discordgo.Session, message *discordgo.MessageCreate, kind media.Kind) (media.Candidate, error) {
	req := media.Request{Kinds: []media.Kind{kind}, Count: 1}
	found, err := media.Find(session, message, []media.Request{req}, media.DefaultHistoryLimit)
	if err != nil {
		return media.Candidate{}, err
	}
	return found[0][0], nil
}

func GetImageReference(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	c, err := visualReference(session, message, media.KindImage)
	return c.URL, err
}

func GetGifReference(session *discordgo.Session, message *discordgo.MessageCreate) (string, error) {
	c, err := visualReference(session, message, media.KindGif)
	return c.URL, err
}

func prepareVisualFiles(session *discordgo.Session, msg *discordgo.MessageCreate, kind media.Kind) (string, string, func(), error) {
	c, err := visualReference(session, msg, kind)
	if err != nil {
		return "", "", nil, err
	}
	file, cleanup, err := media.OpenVideoFile(c)
	if err != nil {
		return "", "", nil, err
	}
	return file.Path, file.Output, cleanup, nil
}

func PrepareGifFiles(session *discordgo.Session, msg *discordgo.MessageCreate) (string, string, func(), error) {
	return prepareVisualFiles(session, msg, media.KindGif)
}

func PrepareImageFiles(session *discordgo.Session, msg *discordgo.MessageCreate) (string, string, func(), error) {
	return prepareVisualFiles(session, msg, media.KindImage)
}

func UploadImage(cmd *commands.Command, filename, caption string) error {
	return cmd.ReplyFileWithContent(caption, filename, "processed"+filepath.Ext(filename))
}
