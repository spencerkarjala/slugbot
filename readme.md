## Switching models

When a queued command would unload the current image, audio, or video model,
Slugbot asks for confirmation in a separate reply. Only the person who sent
the command can decide. React with ✅ within 10 seconds to switch, or ❌ to
cancel immediately. The queue waits for the decision. A timeout cancels
that request and keeps the current model loaded.

For example, if Klein is loaded and you accidentally send `.simagine`,
react with ❌ and edit the command to `.simagine2`. Requests that reuse
the loaded model or start with no model loaded run without confirmation.

### Idle memory

One Go model manager controls the slot for image, audio and video jobs. For
Klein, Schnell, Stable Audio Open 1.0 and Stable Audio 3 Medium or Medium Base,
Go keeps weights in VRAM while the Python worker exits after one idle minute.
Set `SLUGBOT_WORKER_IDLE=15s` for a shorter interval or `0s` to retire Python
after each job. Animations count as one job. The next request starts Python
and reconnects to the weights. Prompt caches and CUDA graphs warm up again.

MiniMax H3 uses ComfyUI to move layers between devices. When its worker exits,
the slot empties and the next video request reloads H3. One-shot commands
also use the shared slot and release it when they finish.

## Experimental Klein generation and editing

`.simagine2hack --seed 42 a blue kettle` takes the same text and flags as
`.simagine2`. To edit, reply to an image, GIF, or video with
`.sedit2hack --seed 42 make the kettle blue`, or attach the media.
It supports the same flags and output formats as `.sedit2`. Both experimental
commands share the resident FLUX.2 Klein 4B worker with the regular commands.

The experiment stops Qwen at the last layer Klein uses and caches the four
most recent prompt embeddings. On supported CUDA systems, a Triton kernel
combines the rotary embedding operations. The worker falls back to Diffusers
if Triton is unavailable. Animated edits exchange raw RGBA frames and reuse
the previous result for identical consecutive frames, preserving timing.
CUDA graph replay covers 512×512 text generation and edit canvases up to
1,048,576 pixels after padding. Larger edits still use the faster text encoder.
Only one graph is kept, so switching canvas or mode requires warmup. A regular Klein
request releases the experimental cache and graph. To compare warm requests,
run each command several times in a row and check the worker timings.

## Text to video

`.svideo a red paper boat drifting across a blue pond` generates a silent
24 fps MP4 locally with [MiniMax H3](https://www.minimax.io/news/minimax-h3-open-source).
Only the text prompt is used. Replies and attachments supply no input.

By default the video is 5 seconds at 832×480 with 20 sampling steps and a
random seed. Use `.svideo --length 6 --seed 42 --width 480 --height 832 a falling leaf`
for a portrait clip. Run `.svideo --help` for flags and limits.

On the bot host, install FFmpeg (including ffprobe) and prepare the local
worker once from the repository root.

```sh
cd pyproject/minimax-h3
uv sync --frozen --python 3.12
.venv/bin/python generate.py --download-only
```

This installs a pinned [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
inference backend and about 42 GB of [H3 weights](https://huggingface.co/Comfy-Org/MiniMax-H3)
under `models/minimax-h3/`. The worker runs in the bot's shared GPU queue
and needs no ComfyUI server. It reuses the model between consecutive requests.

## Image and video edits

Reply to an image, GIF, or video with `.sedit <prompt>` or `.sedit2 <prompt>`.
You can also attach the file to the command. Videos in Discord media galleries
work the same way as uploaded videos.

The bot edits each frame with the same seed. Videos return as MP4 with the
original frame timing and audio when present. GIFs return as animated WebP.
For a long video, use `.sim snip` first to reduce the number of frames to edit.

## GIF conversion

Reply to a video or image with `.sim gif`, attach one to the command, or run
`.sim gif` by itself to use the most recent visual media in the last 50 messages.
The result is an animated WebP, the same format Slugbot uses for GIF edits.
Videos loop silently with their original timing. A still image becomes a
single 50 ms frame. Reply to the result with `.sim frametime 125` to set
each frame to 125 ms.

## Concatenation

Use `.sim concat` to play two images, GIFs, or videos in sequence. Attach
both files in playback order, or attach the first and reply to the second.
The bot fills missing slots from the last 50 messages, newest first.

| Inputs in either order | Output |
| --- | --- |
| GIF + GIF, GIF + video, GIF + image | Silent animated WebP |
| Image + image | Two-frame animated WebP |
| Video + video, video + image | MP4 with audio when available |

Each input plays once per sequence. Each still adds one 50 ms frame.
A five-frame GIF followed by an eight-frame GIF makes a 13-frame animation.
Smaller frames are centered with transparent padding for WebP or black
padding for MP4.

## Video clips

Use `.sim snip <start> <end> [url]` to extract a clip.

- `.sim snip 5:08 5:30` returns a 22-second MP4 with audio when available.
- `.sim snip 5 12 https://youtu.be/jNQXAC9IVRw` supplies a YouTube link.
- `.sim snip 1.25 4.5 https://example.org/video.mp4` supplies a direct video link.

Use seconds, `MM:SS`, or `HH:MM:SS` for both timestamps.
The bot uses a link or attachment on the command first, then a message you
replied to. With neither, it searches the previous 50 messages in the channel.

Direct video files can be up to 200 MiB. YouTube clips can be up to 20 minutes
even when the original video is longer. Discord upload limits still apply.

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

## Media lookup

All commands use `internal/media` to select inputs. Declare the media kinds,
count, and any file restrictions in a `media.Request`. Keep channel history
queries inside `media.Find`. Use a zero history limit for optional inputs
such as audio for a text prompt.

Discord attachments, embeds, and media components share the same lookup.
You can reply directly to a forwarded message. Slugbot reads the media
Discord included in the forward, even if it cannot access the original channel.
Bot uploads are eligible inputs. An explicit reply with no matching media
stops the search. Commands that need two inputs can fill the second slot
from history without counting the reply twice.

YouTube and direct video links are separate, opt-in media kinds.
`internal/media/links` handles YouTube extraction and downloads, including
timestamped sections. Use `media.Download` or `media.DownloadContext` for
media files.
