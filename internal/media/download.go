package media

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"

	"slugbot/internal/media/links"
)

func Download(c Candidate) (path string, cleanup func(), err error) {
	return DownloadContext(context.Background(), c, 0)
}

var linkClient = links.NewClient()

// DownloadContext fetches a media file. A positive limit caps the downloaded bytes.
func DownloadContext(ctx context.Context, c Candidate, limit int64) (path string, cleanup func(), err error) {
	if c.Kind == KindYouTube {
		return "", nil, fmt.Errorf("YouTube requires a stream download")
	}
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
	client := http.DefaultClient
	if c.Source == SourceLink || (c.Kind == KindVideo && c.Source != SourceAttachment) {
		client = linkClient
	}
	return downloadFile(ctx, client, c.URL, ext, limit)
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

func downloadFile(ctx context.Context, client *http.Client, rawURL, ext string, limit int64) (path string, cleanup func(), err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil || req.URL.User != nil {
		return "", nil, fmt.Errorf("invalid media URL")
	}
	resp, err := client.Do(req)
	if err != nil {
		return "", nil, fmt.Errorf("failed to download media")
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", nil, fmt.Errorf("failed to download media: HTTP %d", resp.StatusCode)
	}
	body := io.Reader(resp.Body)
	if limit > 0 {
		if resp.ContentLength > limit {
			return "", nil, fmt.Errorf("media exceeds the %d MiB download limit", limit>>20)
		}
		body = io.LimitReader(body, limit+1)
	}
	tmp, err := os.CreateTemp("", "media-in-*"+ext)
	if err != nil {
		return "", nil, fmt.Errorf("failed to create temp file: %w", err)
	}
	remove := func() { os.Remove(tmp.Name()) }
	n, err := io.Copy(tmp, body)
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		remove()
		return "", nil, fmt.Errorf("failed to save media: %w", err)
	}
	if limit > 0 && n > limit {
		remove()
		return "", nil, fmt.Errorf("media exceeds the %d MiB download limit", limit>>20)
	}
	return tmp.Name(), remove, nil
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
