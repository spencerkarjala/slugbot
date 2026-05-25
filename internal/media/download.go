package media

import (
	"fmt"
	"io"
	"net/http"
	"os"
)

func Download(c Candidate) (path string, cleanup func(), err error) {
	hint := c.Filename
	if hint == "" {
		hint = c.URL
	}
	ext := c.Kind.Extension(hint)

	tmp, err := os.CreateTemp("", "media-in-*"+ext)
	if err != nil {
		return "", nil, fmt.Errorf("failed to create temp file: %w", err)
	}
	defer tmp.Close()

	resp, err := http.Get(c.URL)
	if err != nil {
		os.Remove(tmp.Name())
		return "", nil, fmt.Errorf("failed to download %s: %w", c.URL, err)
	}
	defer resp.Body.Close()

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
