package helpers

import (
	"fmt"
	"net/http"

	"slugbot/internal/media"
)

func GetMimeTypeFromURL(url string) (string, error) {
	resp, err := http.Head(url)
	if err != nil {
		return "", fmt.Errorf("failed to fetch MIME type: %w", err)
	}
	defer resp.Body.Close()

	contentType := resp.Header.Get("Content-Type")
	if contentType == "" {
		return "", fmt.Errorf("no MIME type found for URL: %s", url)
	}
	return contentType, nil
}

func GetFileExtensionFromMimeType(mimeType string) (string, error) {
	switch mimeType {
	case "image/gif":
		return "gif", nil
	case "image/jpeg":
		return "jpg", nil
	case "image/png":
		return "png", nil
	case "image/webp":
		return "webp", nil
	case "image/bmp":
		return "bmp", nil
	case "video/mp4":
		return "mp4", nil
	case "video/webm":
		return "webm", nil
	case "video/ogg":
		return "ogv", nil
	case "video/avi":
		return "avi", nil
	case "video/mkv":
		return "mkv", nil
	case "video/quicktime":
		return "mov", nil
	case "video/x-flv":
		return "flv", nil
	case "audio/mpeg":
		return "mp3", nil
	case "audio/ogg":
		return "ogg", nil
	case "audio/wav":
		return "wav", nil
	case "audio/flac":
		return "flac", nil
	default:
		return "", fmt.Errorf("unsupported MIME type: %s", mimeType)
	}
}

func GetFileExtensionFromURL(imageURL string) (string, error) {
	mimeType, err := GetMimeTypeFromURL(imageURL)
	if err != nil {
		return "", fmt.Errorf("couldn't determine mime type: %w", err)
	}
	fileExtension, err := GetFileExtensionFromMimeType(mimeType)
	if err != nil {
		return "", fmt.Errorf("coudn't determine file extension: %w", err)
	}
	return fileExtension, nil
}

func DownloadImage(imageURL string) (string, error) {
	fileExtension, err := GetFileExtensionFromURL(imageURL)
	if err != nil {
		return "", fmt.Errorf("coudn't determine file extension: %w", err)
	}

	filename := "image." + fileExtension
	file, _, err := media.Download(media.Candidate{
		URL: imageURL, Filename: filename, Kind: media.Classify(imageURL, "", filename), Source: media.SourceLink,
	})
	return file, err
}
