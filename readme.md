## YouTube downloads

Use `.sim download <YouTube link>` to post that video as a playable MP4.
A supplied link takes priority over a reply. Without a link, `.sim download`
uses the message you replied to or, for a standalone command, the most recent
YouTube video in the previous 50 messages.

The bot needs a recent `yt-dlp`, `ffmpeg` with libx264 and AAC, and `ffprobe`
on its PATH. For full YouTube format support, install yt-dlp with its EJS
component and a supported Deno or Node.js runtime.

The command skips live streams and videos longer than 20 minutes. It sets a
200 MiB download limit per source stream and a five-minute processing timeout.
The bot compresses the MP4 if needed and reports when the full video won't fit
in a Discord upload.
