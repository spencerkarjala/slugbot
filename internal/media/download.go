package media

import (
	"fmt"
	"io"
	"net/http"
	"os"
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
	return downloadFile(c.URL, ext)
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
