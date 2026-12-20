package media

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestAnimatedProxyURL(t *testing.T) {
	const proxy = "https://media.discordapp.net/external/hash/https/example.org/image.webp"
	const signed = "?token=a%2Bb+c&width=108"
	require.Equal(t, proxy+signed+"&animated=true", animatedProxyURL(proxy+signed+"&animated=false"))
	require.Equal(t, proxy+"?animated=true", animatedProxyURL(proxy+"?animated=true"))
	for _, raw := range []string{
		"https://gif.fxtwitter.com/tweet_video/example.webp",
		"https://cdn.discordapp.com/attachments/1/2/image.webp" + signed,
		"https://images-ext-1.discordapp.net.example.org/image.webp" + signed,
	} {
		require.Equal(t, raw, animatedProxyURL(raw))
	}
}
