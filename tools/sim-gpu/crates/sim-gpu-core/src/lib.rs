use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result};
use color_quant::NeuQuant;
use gif::{DisposalMethod, Encoder, Frame, Repeat};
use image::{AnimationDecoder, ImageFormat, ImageReader};

pub use anyhow;
pub use cudarc;

const ALPHA_THRESHOLD: u8 = 128;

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
    if path.is_dir() {
        let mut frames = Vec::new();
        let mut dimensions = None;
        for index in 0.. {
            let frame = path.join(format!("frame-{index:08}.pam"));
            if !frame.try_exists()? {
                break;
            }
            let image = image::open(&frame)?.into_rgba8();
            let size = image.dimensions();
            anyhow::ensure!(
                size == *dimensions.get_or_insert(size),
                "frame dimensions changed"
            );
            frames.push(image.into_raw());
        }
        let (width, height) = dimensions.context("no input frames")?;
        return Ok(InputImage {
            frames,
            width,
            height,
            delays_centi: None,
        });
    }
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

/// Decide how many output frames to render and validate the `--frames` flag against
/// whether the source is animated.
pub fn resolve_frame_count(
    input: &InputImage,
    requested: Option<u32>,
    default_static: u32,
) -> Result<u32> {
    if input.is_animated() && requested.is_some() {
        anyhow::bail!(
            "--frames cannot be used with an animated input; frame count is fixed by the source ({})",
            input.frames.len()
        );
    }
    Ok(if input.is_animated() {
        input.frames.len() as u32
    } else {
        requested.unwrap_or(default_static)
    })
}

pub fn concat_frames(input: &InputImage) -> Vec<u8> {
    let frame_bytes = (input.width as usize) * (input.height as usize) * 4;
    let mut out = Vec::with_capacity(input.frames.len() * frame_bytes);
    for f in &input.frames {
        out.extend_from_slice(f);
    }
    out
}

pub fn output_delays(input: &InputImage, n_frames: usize, default_centi: u16) -> Vec<u16> {
    match &input.delays_centi {
        Some(d) => d.clone(),
        None => vec![default_centi; n_frames],
    }
}

/// Write full-color frames for the bot's shared animation encoder.
pub fn write_frame_directory(path: &Path, pixels: &[u8], width: u32, height: u32) -> Result<()> {
    let size = width as usize * height as usize * 4;
    for (index, frame) in pixels.chunks_exact(size).enumerate() {
        image::save_buffer(
            path.join(format!("frame-{index:08}.pam")),
            frame,
            width,
            height,
            image::ColorType::Rgba8,
        )?;
    }
    Ok(())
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

    // If ANY frame has transparent pixels, every frame must be encoded with a
    // reserved transparent palette index — otherwise the first opaque frame's
    // structure makes some decoders (Discord) treat the whole animation as opaque.
    let needs_transparency = frames
        .chunks_exact(frame_bytes)
        .any(|f| f.chunks_exact(4).any(|p| p[3] < ALPHA_THRESHOLD));

    let file = std::fs::File::create(path)
        .with_context(|| format!("creating gif at {}", path.display()))?;
    let mut encoder = Encoder::new(file, width, height, &[])?;
    encoder.set_repeat(Repeat::Infinite)?;

    for i in 0..n_frames {
        let start = i * frame_bytes;
        let pixels = &frames[start..start + frame_bytes];
        let frame = quantize_frame(pixels, width, height, delays_centi[i], needs_transparency);
        encoder.write_frame(&frame)?;
    }
    Ok(())
}

fn quantize_frame(
    rgba: &[u8],
    w: u16,
    h: u16,
    delay_centi: u16,
    declare_transparent: bool,
) -> Frame<'static> {
    if !declare_transparent {
        let mut buf = rgba.to_vec();
        let mut frame = Frame::from_rgba_speed(w, h, &mut buf, 10);
        frame.delay = delay_centi;
        frame.dispose = DisposalMethod::Background;
        return frame;
    }

    let opaque: Vec<u8> = rgba
        .chunks_exact(4)
        .filter(|p| p[3] >= ALPHA_THRESHOLD)
        .flat_map(|p| p.iter().copied())
        .collect();

    if opaque.is_empty() {
        let palette = vec![0u8, 0, 0];
        let buffer = vec![0u8; (w as usize) * (h as usize)];
        let mut frame = Frame::from_palette_pixels(w, h, buffer, palette, Some(0));
        frame.delay = delay_centi;
        frame.dispose = DisposalMethod::Background;
        return frame;
    }

    let nq = NeuQuant::new(10, 255, &opaque);
    let mut palette = nq.color_map_rgb();
    palette.extend_from_slice(&[0, 0, 0]);

    let mut indices = Vec::with_capacity((w as usize) * (h as usize));
    for chunk in rgba.chunks_exact(4) {
        if chunk[3] < ALPHA_THRESHOLD {
            indices.push(255u8);
        } else {
            indices.push(nq.index_of(chunk) as u8);
        }
    }

    let mut frame = Frame::from_palette_pixels(w, h, indices, palette, Some(255));
    frame.delay = delay_centi;
    frame.dispose = DisposalMethod::Background;
    frame
}
