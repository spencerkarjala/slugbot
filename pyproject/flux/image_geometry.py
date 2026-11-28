"""Resolve edit dimensions and pad to FLUX's 16-pixel latent grid."""

import numpy as np
from PIL import Image, ImageOps


def prepare_image(init_image, width=None, height=None):
    """Return a padded RGB source, exact output size, and model canvas size.

    Omitted dimensions inherit the EXIF-oriented source size (512 for text-only
    requests). Edge padding avoids stretching or discarding source pixels; the
    generated image is cropped back to output_size before saving.
    """
    image = None
    if init_image:
        with Image.open(init_image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

    source_size = image.size if image is not None else (512, 512)
    output_size = (
        width if width is not None else source_size[0],
        height if height is not None else source_size[1],
    )
    canvas_size = tuple((dimension + 15) // 16 * 16 for dimension in output_size)
    if image is not None:
        if image.size != output_size:
            image = image.resize(output_size, Image.Resampling.LANCZOS)
        if image.size != canvas_size:
            pixels = np.pad(
                np.asarray(image),
                ((0, canvas_size[1] - image.height), (0, canvas_size[0] - image.width), (0, 0)),
                mode="edge",
            )
            image = Image.fromarray(pixels)
    return image, output_size, canvas_size
