package discord

import "github.com/bwmarrin/discordgo"

// Discord's per-file upload limit depends on the destination guild's boost tier.
// DMs and unboosted/tier-1 guilds get 25 MB, tier 2 gets 50 MB, tier 3 gets 100 MB.
const (
	UploadLimitDefault int64 = 25 * 1024 * 1024
	UploadLimitTier2   int64 = 50 * 1024 * 1024
	UploadLimitTier3   int64 = 100 * 1024 * 1024
)

// UploadLimitBytes returns the per-file upload cap for the given guild. When
// guildID is empty (DMs) or the API call fails, falls back to the unboosted
// default.
func UploadLimitBytes(s *discordgo.Session, guildID string) int64 {
	if guildID == "" {
		return UploadLimitDefault
	}
	guild, err := s.Guild(guildID)
	if err != nil {
		return UploadLimitDefault
	}
	switch guild.PremiumTier {
	case discordgo.PremiumTier2:
		return UploadLimitTier2
	case discordgo.PremiumTier3:
		return UploadLimitTier3
	default:
		return UploadLimitDefault
	}
}
