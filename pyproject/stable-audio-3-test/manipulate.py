#!/usr/bin/env python
"""Stable Audio 3 sandbox: autoencoder roundtrip with on-manifold shuffling.

This script is intentionally NOT a generator. There is no prompt, no diffusion,
no CFG. It loads the model purely to use its autoencoder, then runs:

    input audio
        ↓  pretransform.encode
    latents
        ↓  (optional shuffle hook at some site)
        ↓  pretransform.decode
    output audio

The shuffle hook **permutes activations along the time axis** at some chosen
site (bottleneck output by default, or any `decoder.layers[N]` via --layer).
Because every output frame is a real frame the downstream layers have seen
before, the result stays on-manifold — unlike a random additive warp which
pushes activations off-manifold and decodes as noise.

One knob — `--clusters K`:
  K=1  (default) full random permutation of every frame. Granular-synthesis-
                 like cut-up of the input.
  K>1            k-means into K groups by channel-vector similarity, then
                 reorder the time axis so frames of the same cluster sit
                 adjacent. Cluster runs appear in the order each cluster
                 first appears in the input; within each run, frames keep
                 their original temporal order. Similar moments get
                 collected into contiguous blocks.

The hook is process-local — either an instance-method assignment on
bottleneck.decode, or a register_forward_hook on a decoder.layers[N]
nn.Module. The class, the source on disk, and any other process loading the
model are all untouched. Both disappear with this subprocess.
"""
import gc

# Python 3.12.x has a known segfault in deduce_unreachable when collecting
# cycles touched by PyTorch/CUDA extensions. This is a one-shot subprocess —
# refcounting handles all real cleanup; the OS reclaims the rest on exit.
gc.disable()

import argparse
import atexit
import os
import sys
from typing import TextIO

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torchaudio
from stable_audio_3 import StableAudioModel


class ProgressWriter:
    """Wraps a stream to capture tqdm-style \\r progress lines into a file."""

    def __init__(self, stream: TextIO, fname: str) -> None:
        self._stream = stream
        self._fname = fname

    def write(self, data: str) -> None:
        self._stream.write(data)
        if not data or data[0] != "\r":
            return
        try:
            with open(self._fname, "w") as f:
                f.write("`" + data[1:].rstrip("\n") + "`")
        except Exception:
            pass

    def flush(self) -> None:
        self._stream.flush()


VALID_MODELS = (
    "medium",
    "medium-base",
    "small-music",
    "small-music-base",
    "small-sfx",
    "small-sfx-base",
)


# decoder.layers[N] for the medium-model SAMEDecoder uses different shape
# conventions per layer because Transpose() blocks live between the projection
# and the resampling block. We need to know which axis is "time" at each site
# so the permutation hits the right dim.
#   layer 0 (Transpose out):  [B, T,    C=32]    → time dim = 1
#   layer 1 (Linear   out):   [B, T,    1536]   → time dim = 1
#   layer 2 (Transpose out):  [B, 1536, T]      → time dim = -1
#   layer 3 (TRB      out):   [B, 512,  T*16]   → time dim = -1
LAYER_TIME_DIM = {0: 1, 1: 1, 2: -1, 3: -1}


def vram_gb() -> float:
    return torch.cuda.memory_allocated() / 1024**3


class TimestepShuffler:
    """Permute frames along the time axis of an activation tensor.

    Stays on-manifold by construction: every output frame is an existing input
    frame, only its time index changes. The downstream decoder layers were
    trained to consume frames from this exact distribution, so the result is
    coherent (a re-arrangement) rather than noisy.

    `clusters` is the only knob:
      clusters=1   full random permutation of every frame.
      clusters=K   k-means into K groups by channel-vector similarity, then
                   reorder the time axis so same-cluster frames sit adjacent.
                   Cluster runs are ordered by first-appearance; within each
                   run, frames keep their original temporal order.
    """

    def __init__(self, clusters: int, seed: int = 0) -> None:
        self.clusters = clusters
        self.seed = seed
        # CPU generator so we don't perturb torch's global RNG.
        self._gen = torch.Generator(device="cpu").manual_seed(seed)

    def __call__(self, y: torch.Tensor, time_dim: int) -> torch.Tensor:
        T = y.shape[time_dim]
        if T < 2:
            return y
        if self.clusters <= 1:
            perm = torch.randperm(T, generator=self._gen)
        else:
            perm = self._kmeans_perm(y, time_dim)
        return torch.index_select(y, dim=time_dim, index=perm.to(y.device))

    def _kmeans_perm(self, y: torch.Tensor, time_dim: int) -> torch.Tensor:
        # Build a [T, F] frame matrix from the first batch item, moving the
        # time axis to dim 0 and flattening everything else into the feature
        # axis. Clustering on one batch is fine (the model is run with batch=1).
        y0 = y.select(0, 0)                                # drop batch
        td0 = (time_dim - 1) if time_dim > 0 else time_dim # account for the select
        frames = y0.movedim(td0, 0).contiguous()           # [T, ...]
        T = frames.shape[0]
        feats = frames.reshape(T, -1).float().cpu()        # k-means on CPU/fp32

        K = min(self.clusters, T)
        labels = self._kmeans(feats, K, iters=10)          # [T] in 0..K-1

        # Single pass: collect each cluster's frame indices in original temporal
        # order, and track the order in which each cluster's first frame is seen
        # so we can emit cluster runs in first-appearance order.
        cluster_order: list[int] = []
        members: dict[int, list[int]] = {}
        for t in range(T):
            c = int(labels[t])
            if c not in members:
                members[c] = []
                cluster_order.append(c)
            members[c].append(t)

        # Concatenate cluster runs. out_to_in[i] is the original time index of
        # the frame that should land at output position i.
        out_to_in: list[int] = []
        for c in cluster_order:
            out_to_in.extend(members[c])
        return torch.tensor(out_to_in, dtype=torch.long)

    def _kmeans(self, x: torch.Tensor, K: int, iters: int) -> torch.Tensor:
        """Plain Lloyd's algorithm on x of shape [T, F]. Returns labels [T]."""
        T = x.shape[0]
        init_idx = torch.randperm(T, generator=self._gen)[:K]
        centroids = x[init_idx].clone()
        labels = torch.zeros(T, dtype=torch.long)
        for _ in range(iters):
            # [T, K] pairwise L2 distances.
            dists = torch.cdist(x.unsqueeze(0), centroids.unsqueeze(0)).squeeze(0)
            new_labels = dists.argmin(dim=1)
            if torch.equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(K):
                mask = labels == k
                if mask.any():
                    centroids[k] = x[mask].mean(dim=0)
                # Empty clusters keep their old centroid.
        return labels


def install_shuffle_patch(model: StableAudioModel, clusters: int, layer: int | None) -> None:
    """Install the timestep shuffle at bottleneck.decode (layer=None) or at
    decoder.layers[N] (layer=N). Both paths are process-local."""
    shuffler = TimestepShuffler(clusters=clusters)

    if layer is None:
        bottleneck = model.model.pretransform.model.bottleneck
        orig_decode = bottleneck.decode

        def wrapped_decode(x, **kwargs):
            return shuffler(orig_decode(x, **kwargs), time_dim=-1)

        bottleneck.decode = wrapped_decode
        print(f"  Installed bottleneck-decode shuffle: clusters={clusters}", flush=True)
        return

    decoder = model.model.pretransform.model.decoder
    n = len(decoder.layers)
    if layer < 0 or layer >= n:
        raise ValueError(f"--layer {layer} out of range; decoder.layers has {n} entries (0..{n - 1})")
    target = decoder.layers[layer]
    time_dim = LAYER_TIME_DIM.get(layer, -1)

    def hook(_module, _inputs, output):
        return shuffler(output, time_dim=time_dim)

    target.register_forward_hook(hook)
    print(f"  Installed layer-{layer} shuffle ({type(target).__name__}, time_dim={time_dim}): "
          f"clusters={clusters}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stable Audio 3 autoencoder with timestep-shuffle hook")
    parser.add_argument("--model", default="medium", choices=VALID_MODELS)
    parser.add_argument("--input", required=True,
                        help="audio file to round-trip through the autoencoder")
    parser.add_argument("--output", default="output.flac")
    parser.add_argument("--progress_file", default=None)
    parser.add_argument("--clusters", type=int, default=1,
                        help="K for k-means timestep grouping. K=1 (default) = one cluster = "
                             "full random permutation of every frame. K>1 = cluster frames by "
                             "channel-vector similarity into K groups, permute within each.")
    parser.add_argument("--layer", type=int, default=None,
                        help="if set, register the shuffle on decoder.layers[N] via forward_hook "
                             "instead of patching bottleneck.decode. For the medium model: "
                             "0=Transpose, 1=Linear(32→1536) — widest channels, 2=Transpose, "
                             "3=TransformerResamplingBlock(1536→512, stride=16) — the real decoder work.")
    args = parser.parse_args()

    if args.progress_file:
        try:
            open(args.progress_file, "w").close()
        except Exception:
            pass

        def _cleanup():
            try:
                os.remove(args.progress_file)
            except OSError:
                pass

        atexit.register(_cleanup)
        sys.stderr = ProgressWriter(sys.stderr, args.progress_file)

    print(f"Loading Stable Audio 3 model '{args.model}'...", flush=True)
    model = StableAudioModel.from_pretrained(args.model)
    print(f"VRAM after load: {vram_gb():.2f} GB", flush=True)

    install_shuffle_patch(model, args.clusters, args.layer)

    print(f"Loading input audio from '{args.input}'", flush=True)
    waveform, in_sr = torchaudio.load(args.input)

    ae = model.model.pretransform.model              # AudioAutoencoder
    pretransform = model.model.pretransform          # AutoencoderPretransform

    # The medium model is loaded in fp16, so the input must match its weight
    # dtype — torchaudio.load returns fp32.
    ae_dtype = next(ae.parameters()).dtype

    print("Encoding to latents...", flush=True)
    preprocessed = ae.preprocess_audio_for_encoder(waveform, in_sr=in_sr).to(device=model.device, dtype=ae_dtype)
    with torch.inference_mode():
        latents = pretransform.encode(preprocessed)
        print(f"  latent shape: {tuple(latents.shape)}", flush=True)
        print("Decoding latents back to audio...", flush=True)
        audio_out = pretransform.decode(latents)
    print(f"VRAM peak: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB", flush=True)

    sample_rate = model.model.sample_rate
    out = audio_out[0].to(torch.float32).cpu()
    peak = torch.max(torch.abs(out))
    if peak > 0:
        out = out / peak
    out = out.clamp(-1, 1).mul(32767).to(torch.int16)
    torchaudio.save(args.output, out, sample_rate)
    print(f"Saved audio to {args.output}", flush=True)


if __name__ == "__main__":
    main()
