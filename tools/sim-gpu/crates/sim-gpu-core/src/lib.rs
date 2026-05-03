use std::path::Path;

use anyhow::{Context, Result};
use gif::{Encoder, Frame, Repeat};

pub use anyhow;
pub use cudarc;

pub struct ImageRgba8 {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

pub fn load_image_rgba8(path: &Path) -> Result<ImageRgba8> {
    let img = image::open(path)
        .with_context(|| format!("opening image at {}", path.display()))?
        .to_rgba8();
    let (width, height) = img.dimensions();
    Ok(ImageRgba8 { pixels: img.into_raw(), width, height })
}

pub fn write_rgba_gif(
    path: &Path,
    frames: &[u8],
    width: u16,
    height: u16,
    n_frames: usize,
    delay_centi: u16,
) -> Result<()> {
    let frame_bytes = (width as usize) * (height as usize) * 4;
    anyhow::ensure!(
        frames.len() == n_frames * frame_bytes,
        "frame buffer size mismatch: got {}, expected {}",
        frames.len(),
        n_frames * frame_bytes,
    );

    let file = std::fs::File::create(path)
        .with_context(|| format!("creating gif at {}", path.display()))?;
    let mut encoder = Encoder::new(file, width, height, &[])?;
    encoder.set_repeat(Repeat::Infinite)?;

    for i in 0..n_frames {
        let start = i * frame_bytes;
        let mut buf = frames[start..start + frame_bytes].to_vec();
        let mut frame = Frame::from_rgba_speed(width, height, &mut buf, 10);
        frame.delay = delay_centi;
        encoder.write_frame(&frame)?;
    }
    Ok(())
}
