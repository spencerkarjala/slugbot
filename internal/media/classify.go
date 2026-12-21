package media

import "strings"

func Classify(rawURL, mime, filename string) Kind {
	mime = strings.ToLower(mime)
	ext := extOf(rawURL, filename)

	if mime == "image/gif" || ext == ".gif" {
		return KindGif
	}
	if strings.HasPrefix(mime, "image/") {
		return KindImage
	}
	if strings.HasPrefix(mime, "video/") {
		return KindVideo
	}
	if strings.HasPrefix(mime, "audio/") {
		return KindAudio
	}
	return classifyByExt(ext)
}

func classifyByExt(ext string) Kind {
	switch ext {
	case ".gif":
		return KindGif
	case ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".apng":
		return KindImage
	case ".mp4", ".webm", ".ogv", ".avi", ".mkv", ".mov", ".flv":
		return KindVideo
	case ".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus":
		return KindAudio
	}
	return KindUnknown
}
