package media

import (
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
)

func Download(c Candidate) (path string, cleanup func(), err error) {
	ext := extOf(c.URL, c.Filename)
	if classifyByExt(ext) == KindUnknown {
		kind := c.Kind
		if c.videoBackedGIF {
			kind = KindVideo
		}
		ext = kind.Extension("")
	}
	if c.Kind == KindImage || (c.Kind == KindGif && !c.videoBackedGIF) {
		c.URL = animatedProxyURL(c.URL)
	}
	return downloadFile(c.URL, ext)
}

// Discord's image proxy returns the first frame of animated WebPs by default.
// Request all frames so OpenVideoFile can detect animation from the bytes.
func animatedProxyURL(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return raw
	}
	host, domain, _ := strings.Cut(strings.ToLower(u.Hostname()), ".")
	if domain != "discordapp.net" || (host != "media" && !strings.HasPrefix(host, "images-ext-")) {
		return raw
	}
	// Preserve existing query escapes and ordering on signed URLs.
	params := []string{}
	for param := range strings.SplitSeq(u.RawQuery, "&") {
		key, _, _ := strings.Cut(param, "=")
		if param != "" && key != "animated" {
			params = append(params, param)
		}
	}
	u.RawQuery = strings.Join(append(params, "animated=true"), "&")
	return u.String()
}

func downloadFile(rawURL, ext string) (path string, cleanup func(), err error) {
	tmp, err := os.CreateTemp("", "media-in-*"+ext)
	if err != nil {
		return "", nil, fmt.Errorf("failed to create temp file: %w", err)
	}
	defer tmp.Close()

	resp, err := http.Get(rawURL)
	if err != nil {
		os.Remove(tmp.Name())
		return "", nil, fmt.Errorf("failed to download media: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		os.Remove(tmp.Name())
		return "", nil, fmt.Errorf("failed to download media: HTTP %d", resp.StatusCode)
	}

	if _, err := io.Copy(tmp, resp.Body); err != nil {
		os.Remove(tmp.Name())
		return "", nil, fmt.Errorf("failed to save media: %w", err)
	}

	p := tmp.Name()
	return p, func() { os.Remove(p) }, nil
}

func MakeTempOutput(k Kind, hint string) (path string, cleanup func(), err error) {
	ext := k.Extension(hint)
	tmp, err := os.CreateTemp("", "media-out-*"+ext)
	if err != nil {
		return "", nil, fmt.Errorf("failed to create output temp file: %w", err)
	}
	tmp.Close()
	p := tmp.Name()
	return p, func() { os.Remove(p) }, nil
}
