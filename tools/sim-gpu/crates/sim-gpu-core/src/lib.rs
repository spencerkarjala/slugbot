use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result};
use gif::{Encoder, Frame, Repeat};
use image::{AnimationDecoder, ImageFormat, ImageReader};

pub use anyhow;
pub use cudarc;

pub struct InputImage {
    pub frames: Vec<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub delays_centi: Option<Vec<u16>>,
}

impl InputImage {
    pub fn is_animated(&self) -> bool {
        self.frames.len() > 1
    }
}

pub fn load_input(path: &Path) -> Result<InputImage> {
    let reader = ImageReader::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("sniffing format of {}", path.display()))?;

    if reader.format() == Some(ImageFormat::Gif) {
        return load_animated_gif(path);
    }

    let img = reader
        .decode()
        .with_context(|| format!("decoding {}", path.display()))?
        .to_rgba8();
    let (width, height) = img.dimensions();
    Ok(InputImage { frames: vec![img.into_raw()], width, height, delays_centi: None })
}

fn load_animated_gif(path: &Path) -> Result<InputImage> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening gif at {}", path.display()))?;
    let decoder = image::codecs::gif::GifDecoder::new(BufReader::new(file))
        .with_context(|| format!("decoding gif at {}", path.display()))?;
    let frames = decoder
        .into_frames()
        .collect_frames()
        .context("decoding gif frames")?;

    anyhow::ensure!(!frames.is_empty(), "gif has no frames");

    let (width, height) = frames[0].buffer().dimensions();
    let delays_centi: Vec<u16> = frames
        .iter()
        .map(|f| {
            let (numer, denom) = f.delay().numer_denom_ms();
            let ms = if denom == 0 { 0 } else { numer / denom };
            ((ms / 10).max(1).min(u16::MAX as u32)) as u16
        })
        .collect();
    let frame_buffers: Vec<Vec<u8>> = frames
        .into_iter()
        .map(|f| f.into_buffer().into_raw())
        .collect();

    Ok(InputImage {
        frames: frame_buffers,
        width,
        height,
        delays_centi: Some(delays_centi),
    })
}

pub fn write_rgba_gif(
    path: &Path,
    frames: &[u8],
    width: u16,
    height: u16,
    delays_centi: &[u16],
) -> Result<()> {
    let n_frames = delays_centi.len();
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
        frame.delay = delays_centi[i];
        encoder.write_frame(&frame)?;
    }
    Ok(())
}
