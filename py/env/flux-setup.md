# Slugbot Schnell and Klein setup

| Commands | Model | Editing mode |
| --- | --- | --- |
| `.simagine`, `.sedit` | FLUX.1 Schnell NF4 | Image-to-image with `--strength` |
| `.simagine2`, `.sedit2` | FLUX.2 Klein 4B distilled | Reference-image editing |

The Go bot owns a single model slot. The first Python process requests CUDA
allocations from Go over its worker pipe and uploads the weights. After
`SLUGBOT_WORKER_IDLE` (default `1m`), Go closes the pipe and waits for Python to
exit. A new process uses CUDA IPC to map the same allocations. It rebuilds
the pipeline and reads checkpoint headers, skipping the weight payloads.
Standalone CLI invocations still own their allocations.

The Go process and the workers must see the same CUDA device 0. The driver
library is loaded on demand through cgo. Keep `pyproject/shared_weights.py`
alongside the worker project directories. The client uses PyTorch's private
non-owning storage constructor, so rerun the GPU tests after PyTorch upgrades.
Python's allocator counters exclude the shared blocks. The Go idle log reports
the retained weight size. On a confirmed switch, shutdown or worker error,
Go waits for the importer to exit before freeing those blocks.

Large image-model checkpoint files are read with Linux `O_DIRECT` through
`checkpoint_loader.py`, bypassing the filesystem page cache. The loader also
requests eviction of old cached pages for each checkpoint. It never silently
falls back to cached reads. Config and tokenizer files use ordinary reads.
Temporary CPU loading buffers are released after transfer; inactive image models
are not retained in RAM. Switching models therefore reads weights from disk again.

From the repository root, run the optional CUDA tests with the installed FLUX
environment, Klein tokenizer and scheduler. The image tests use tiny weights.
The optional audio checks load real local checkpoints without sampling.

```bash
SLUGBOT_CUDA_TEST=1 go test -count=1 ./internal/exec
SLUGBOT_AUDIO_TEST=stable-audio go test -count=1 ./internal/exec -run TestAudioReconnect
SLUGBOT_AUDIO_TEST=stable-audio-3-medium go test -count=1 ./internal/exec -run TestAudioReconnect
SLUGBOT_AUDIO_TEST=stable-audio-3-medium-base go test -count=1 ./internal/exec -run TestAudioReconnect
```

## Installation

Use Python 3.11+, CUDA, and `uv`. The tested Diffusers commit is pinned in
`pyproject.toml` and `uv.lock`.

```bash
cd pyproject/flux
uv sync --locked
uv run --locked generate_klein.py --download-only
uv run --locked generate_klein.py --prompt 'a red cabin beside a lake' --seed 42 --output /tmp/klein.png
```

Schnell uses local NF4 transformer, FP8 T5, CLIP, and VAE files in `flux-files/`.
Klein uses the official components in `klein-files/`; downloading excludes the
duplicate root single-file checkpoint. Both directories are ignored by Git.
Use `generate_klein.py --offload` for standalone trials when another model
occupies the GPU. Bot workers use full residency. Rebuild/restart Slugbot to pick
up the four-command routing and shared residency manager.

## Commands

```text
.simagine --seed 42 e :-1.35
.sedit --strength 0.75 make it glow :-1.35
.simagine2 --seed 42 e :-1.35
.sedit2 make it glow :-1.35
```

Reply to an image or attach one for either edit command. `.sedit` accepts strength
from 0 to 1 (default 0.75). `.sedit2` uses Klein reference conditioning and rejects
`--strength` because it has no equivalent in that pipeline.

Text-to-image defaults to 512×512. Both edit commands default to the input image's
dimensions after EXIF orientation; `--width` and `--height` override their respective
dimensions. Inputs are edge-padded to the models' 16-pixel grid, then the output is
cropped back to the exact requested size. Both models default to four steps and a
random seed. Explicit Klein dimensions must be multiples of 16 and guidance must
be 1 (the default). Schnell accepts
its legacy guidance setting, which its model ignores. Neither model supports
`--negative`; negative whole-prompt weights remain supported.

A trailing `:weight`, for example `e :-1.35`, is stripped before encoding and
scales the **entire predicted clean latent** at every step. Finite negative
weights are accepted without clamping for glowy, abstract effects. This is x0
scaling, not conditional/unconditional CFG. Both implementations use their
sampler's actual current sigma and leave `:1` on the original sampling path.

## Tests

```bash
cd pyproject/flux
uv run --locked python -m unittest test_generate_local test_fp8_loader test_klein_prompt_weight test_generate_klein test_edit_dimensions
```

Tests cover shifted scheduler math, bitwise unit-weight equivalence, a tiny real
Klein pipeline, JSON worker reuse, prompt stripping, edit inputs, and rejection
of nonfinite decoded images before conversion to PNG. Edit-size regressions cover
portrait/landscape images, odd dimensions, EXIF rotation, explicit size overrides,
and text-only defaults after edits in the same worker.

Go tests additionally cover all four command registrations, worker reuse, exclusive
model switching, concurrent requests, option routing, and failure recovery.
