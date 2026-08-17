# Flux Image Generation Setup

## Overview

This project uses Black Forest Labs' Flux.1-schnell model for text-to-image and image-to-image generation.

## Requirements

- Python 3.11+
- CUDA-capable GPU with ~8GB VRAM (for schnell model)
- UV package manager
- HuggingFace account with model access

## Setup Instructions

### 1. Install UV (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Sync the Python environment

```bash
cd pyproject/flux
uv sync
```

### 3. HuggingFace Authentication (REQUIRED)

The Flux.1-schnell model is gated and requires authentication:

1. Create a HuggingFace account at https://huggingface.co
2. Accept the license at https://huggingface.co/black-forest-labs/FLUX.1-schnell
3. Create an access token at https://huggingface.co/settings/tokens

**Option A: Environment variable (recommended for deployment)**

Set `HF_TOKEN` in your environment:

```bash
export HF_TOKEN="hf_your_token_here"
```

Add this to `~/.bashrc` or `~/.zshrc` to persist it.

**Option B: CLI login (stores in ~/.cache/huggingface)**

```bash
cd pyproject/flux
uv run huggingface-cli login
```

Enter your token when prompted.

### 4. Pre-download Models (optional)

Models are downloaded automatically on first run. To pre-download:

```bash
cd pyproject/flux
uv run python -c "from diffusers import FluxPipeline; FluxPipeline.from_pretrained('black-forest-labs/FLUX.1-schnell')"
```

## Testing

### Text-to-Image

```bash
cd pyproject/flux
uv run generate.py --prompt "a cat wearing a top hat" --output test.png
```

### Image-to-Image

```bash
cd pyproject/flux
uv run generate.py --prompt "make it a painting" --init_image test.png --output test_edited.png
```

## Command Line Options

```
--prompt          Text prompt (required)
--output          Output file path (default: output.png)
--progress_file   File for progress tracking
--init_image      Input image for img2img mode
--strength        Img2img strength 0.0-1.0 (default: 0.75)
--width           Output width (default: 1024)
--height          Output height (default: 1024)
--steps           Inference steps (default: 4)
--guidance_scale  CFG scale (default: 0.0 for schnell)
--seed            RNG seed, -1 for random (default: -1)
```

## Notes

- Flux.1-schnell uses 4 steps by default (optimized for speed)
- Guidance scale of 0.0 is recommended for schnell
- VRAM usage: ~8GB for 1024x1024 images
- First run will download ~24GB of model weights
