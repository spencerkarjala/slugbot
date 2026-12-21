package media

import (
	"net/url"
	"path"
	"strings"
)

type Kind int

const (
	KindUnknown Kind = iota
	KindImage
	KindGif
	KindVideo
	KindAudio
	KindYouTube
	KindVideoLink
)

func (k Kind) String() string {
	switch k {
	case KindImage:
		return "image"
	case KindGif:
		return "gif"
	case KindVideo:
		return "video"
	case KindAudio:
		return "audio"
	case KindYouTube:
		return "YouTube video"
	case KindVideoLink:
		return "video link"
	}
	return "unknown"
}

func (k Kind) Extension(hint string) string {
	if hint != "" {
		ext := extOf(hint, hint)
		if ext != "" && classifyByExt(ext) == k {
			return ext
		}
	}
	switch k {
	case KindImage:
		return ".png"
	case KindGif:
		return ".gif"
	case KindVideo:
		return ".mp4"
	case KindAudio:
		return ".wav"
	}
	return ""
}

func extOf(rawURL, filename string) string {
	if filename != "" {
		if ext := strings.ToLower(path.Ext(filename)); ext != "" {
			return ext
		}
	}
	if rawURL == "" {
		return ""
	}
	if u, err := url.Parse(rawURL); err == nil {
		return strings.ToLower(path.Ext(u.Path))
	}
	return strings.ToLower(path.Ext(rawURL))
}
