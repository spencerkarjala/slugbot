# Slugbot Schnell and Klein setup

| Commands | Model | Editing mode |
| --- | --- | --- |
| `.simagine`, `.sedit` | FLUX.1 Schnell NF4 | Image-to-image with `--strength` |
| `.simagine2`, `.sedit2` | FLUX.2 Klein 4B distilled | Reference-image editing |

Slugbot keeps one generation model resident across FLUX, Stable Audio 3 Medium
and Medium Base (`.saudio3`), and Stable Audio Open 1.0 (`.saudio`). Repeated
requests for the same checkpoint reuse its Python process. On a model switch,
Slugbot waits for the previous Python process to exit before starting the next
one. One-shot model commands, including Stable Audio Small variants, also
release the resident worker before starting.

Large image-model checkpoint files are read with Linux `O_DIRECT` through
`checkpoint_loader.py`, bypassing the filesystem page cache. The loader also
requests eviction of old cached pages for each checkpoint. It never silently
falls back to cached reads. Config and tokenizer files use ordinary reads.
Temporary CPU loading buffers are released after transfer; inactive image models
are not retained in RAM. Switching models therefore reads weights from disk again.

The workers launch their project's `.venv/bin/python` directly so that forced
shutdown can terminate the process that owns the model. Run `uv sync` in each
worker's Python project after dependency changes. Shutdown releases the current
resident model.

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
