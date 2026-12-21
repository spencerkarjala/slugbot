package video

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"strings"
	"syscall"
	"time"

	"slugbot/internal/media"
)

func directVideoURL(link string) string {
	if !strings.Contains(link, "://") {
		link = "https://" + link
	}
	u, err := url.Parse(link)
	if err != nil || u.User != nil || u.Hostname() == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return ""
	}
	if media.Classify(link, "", "") != media.KindVideo {
		return ""
	}
	return link
}

// Check the actual dial address after DNS resolution, including on redirects.
// A chat link must not grant access to services on the bot's local network.
func checkVideoAddress(_, address string, _ syscall.RawConn) error {
	addr, err := netip.ParseAddrPort(address)
	if err != nil {
		return err
	}
	ip := addr.Addr().Unmap()
	if !ip.IsGlobalUnicast() || ip.IsPrivate() || netip.MustParsePrefix("100.64.0.0/10").Contains(ip) {
		return errors.New("video address is not public")
	}
	return nil
}

var videoClient = &http.Client{
	Transport: &http.Transport{
		DialContext:     (&net.Dialer{Timeout: 15 * time.Second, Control: checkVideoAddress}).DialContext,
		IdleConnTimeout: 30 * time.Second,
	},
}

func downloadVideoFile(ctx context.Context, link, path string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, link, nil)
	if err != nil || req.URL.User != nil {
		return errors.New("invalid video URL")
	}
	resp, err := videoClient.Do(req)
	if err != nil {
		return errors.New("couldn't download the video")
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return errors.New("couldn't download the video")
	}
	const limit = 200 << 20
	tooLarge := errors.New("video exceeds the 200 MiB download limit")
	if resp.ContentLength > limit {
		return tooLarge
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	n, err := io.Copy(f, io.LimitReader(resp.Body, limit+1))
	if closeErr := f.Close(); err != nil || closeErr != nil {
		return errors.New("couldn't save the video")
	}
	if n > limit {
		return tooLarge
	}
	return nil
}
