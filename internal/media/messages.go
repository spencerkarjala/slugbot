package media

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"

	"github.com/bwmarrin/discordgo"
)

// Decode just the fields used by the media walker. Discordgo rejects an entire
// history page if even one message (or nested reply) has an unknown component.
type inputMessage struct {
	ID          string                         `json:"id"`
	Content     string                         `json:"content"`
	Attachments []*discordgo.MessageAttachment `json:"attachments"`
	Embeds      []*discordgo.MessageEmbed      `json:"embeds"`
	Components  []json.RawMessage              `json:"components"`
	Snapshots   []struct {
		Message *inputMessage `json:"message"`
	} `json:"message_snapshots"`
}

func (m inputMessage) message() *discordgo.Message {
	msg := &discordgo.Message{ID: m.ID, Content: m.Content, Attachments: m.Attachments, Embeds: m.Embeds}
	for _, raw := range m.Components {
		if component, err := discordgo.MessageComponentFromJSON(raw); err == nil {
			msg.Components = append(msg.Components, component)
		}
	}
	for _, snapshot := range m.Snapshots {
		if snapshot.Message != nil {
			msg.MessageSnapshots = append(msg.MessageSnapshots, discordgo.MessageSnapshot{Message: snapshot.Message.message()})
		}
	}
	return msg
}

func readInputs(s *discordgo.Session, endpoint, bucket string, dst any) error {
	body, err := s.RequestWithBucketID(http.MethodGet, endpoint, nil, bucket)
	if err != nil {
		// RESTError.Error includes the full response body. Keep it out of chat.
		var restErr *discordgo.RESTError
		if errors.As(err, &restErr) && restErr.Response != nil {
			return fmt.Errorf("Discord HTTP %d", restErr.Response.StatusCode)
		}
		return errors.New("Discord request failed")
	}
	if err := json.Unmarshal(body, dst); err != nil {
		return fmt.Errorf("decode Discord messages: %w", err)
	}
	return nil
}

func readReply(s *discordgo.Session, channelID, id string) (*discordgo.Message, error) {
	var reply inputMessage
	if err := readInputs(s, discordgo.EndpointChannelMessage(channelID, id), discordgo.EndpointChannelMessage(channelID, ""), &reply); err != nil {
		return nil, fmt.Errorf("could not read the message you replied to: %w", err)
	}
	return reply.message(), nil
}

func readHistory(s *discordgo.Session, channelID, before string, limit int) ([]inputMessage, error) {
	endpoint := discordgo.EndpointChannelMessages(channelID)
	query := url.Values{"before": {before}, "limit": {strconv.Itoa(limit)}}
	var page []inputMessage
	if err := readInputs(s, endpoint+"?"+query.Encode(), endpoint, &page); err != nil {
		return nil, fmt.Errorf("could not read channel history: %w", err)
	}
	return page, nil
}
