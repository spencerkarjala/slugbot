## YouTube downloads

Use `.sim download` to post the most recent YouTube video from the previous
50 messages in the channel. Reply to a message with `.sim download` to select
that message only.

The bot needs a recent `yt-dlp`, `ffmpeg` with libx264 and AAC, and `ffprobe`
on its PATH. For full YouTube format support, install yt-dlp with its EJS
component and a supported Deno or Node.js runtime.

The command skips live streams and videos longer than 20 minutes. It sets a
200 MiB download limit per source stream and a five-minute processing timeout.
The bot compresses the MP4 if needed and reports when the full video won't fit
in a Discord upload.
