use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/slide.ptx"));
const DEFAULT_FRAMES: u32 = 32;
const DEFAULT_DELAY_CENTI: u16 = 5;

#[derive(Clone, Copy)]
enum Direction {
    Right,
    Left,
    Up,
    Down,
    Ne,
    Nw,
    Se,
    Sw,
}

impl Direction {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "right" => Ok(Self::Right),
            "left" => Ok(Self::Left),
            "up" => Ok(Self::Up),
            "down" => Ok(Self::Down),
            "ne" => Ok(Self::Ne),
            "nw" => Ok(Self::Nw),
            "se" => Ok(Self::Se),
            "sw" => Ok(Self::Sw),
            other => Err(anyhow!(
                "unknown direction `{other}` — expected one of: right, left, up, down, ne, nw, se, sw"
            )),
        }
    }

    fn offsets(self, src_w: f32, src_h: f32, n: f32) -> (f32, f32) {
        let dx = src_w / n;
        let dy = src_h / n;
        match self {
            Self::Right => (dx, 0.0),
            Self::Left => (-dx, 0.0),
            Self::Up => (0.0, -dy),
            Self::Down => (0.0, dy),
            Self::Ne => (dx, -dy),
            Self::Nw => (-dx, -dy),
            Self::Se => (dx, dy),
            Self::Sw => (-dx, dy),
        }
    }
}

struct Args {
    input: PathBuf,
    output: PathBuf,
    frames: Option<u32>,
    direction: Direction,
}

fn parse_args() -> Result<Args> {
    let mut input = None;
    let mut output = None;
    let mut frames = None;
    let mut direction = Direction::Right;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--input" => input = it.next().map(PathBuf::from),
            "--output" => output = it.next().map(PathBuf::from),
            "--frames" => {
                let v = it.next().ok_or_else(|| anyhow!("--frames missing value"))?;
                frames = Some(v.parse().context("--frames must be a positive integer")?);
            }
            "--direction" => {
                let v = it.next().ok_or_else(|| anyhow!("--direction missing value"))?;
                direction = Direction::parse(&v)?;
            }
            other => return Err(anyhow!("unknown argument: {other}")),
        }
    }
    Ok(Args {
        input: input.ok_or_else(|| anyhow!("--input is required"))?,
        output: output.ok_or_else(|| anyhow!("--output is required"))?,
        frames,
        direction,
    })
}

fn main() -> Result<()> {
    let args = parse_args()?;

    let input = sim_gpu_core::load_input(&args.input)?;

    if input.is_animated() && args.frames.is_some() {
        anyhow::bail!(
            "--frames cannot be used with an animated input; frame count is fixed by the source ({})",
            input.frames.len()
        );
    }

    let n: u32 = if input.is_animated() {
        input.frames.len() as u32
    } else {
        args.frames.unwrap_or(DEFAULT_FRAMES)
    };
    let src_frames = input.frames.len() as u32;
    let src_w = input.width;
    let src_h = input.height;
    let dst_w = src_w;
    let dst_h = src_h;

    let frame_bytes = (src_w as usize) * (src_h as usize) * 4;
    let mut src_concat = Vec::with_capacity(input.frames.len() * frame_bytes);
    for f in &input.frames {
        src_concat.extend_from_slice(f);
    }

    let ctx = CudaContext::new(0).context("creating CUDA context on device 0")?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(PTX))?;
    let f = module
        .load_function("slide_kernel")
        .context("loading slide_kernel from PTX")?;

    let src_gpu = stream.clone_htod(&src_concat)?;
    let mut dst_gpu = stream.alloc_zeros::<u8>(n as usize * frame_bytes)?;

    let block = (16u32, 16u32, 1u32);
    let grid = (
        (dst_w + block.0 - 1) / block.0,
        (dst_h + block.1 - 1) / block.1,
        n,
    );
    let cfg = LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: 0,
    };

    let (offset_x, offset_y) = args.direction.offsets(src_w as f32, src_h as f32, n as f32);
    let src_w_i = src_w as i32;
    let src_h_i = src_h as i32;
    let dst_w_i = dst_w as i32;
    let dst_h_i = dst_h as i32;
    let src_frames_i = src_frames as i32;

    let mut launch = stream.launch_builder(&f);
    launch.arg(&mut dst_gpu);
    launch.arg(&src_gpu);
    launch.arg(&src_w_i);
    launch.arg(&src_h_i);
    launch.arg(&dst_w_i);
    launch.arg(&dst_h_i);
    launch.arg(&offset_x);
    launch.arg(&offset_y);
    launch.arg(&src_frames_i);
    unsafe { launch.launch(cfg)? };

    let frames_buf = stream.clone_dtoh(&dst_gpu)?;

    let delays = match input.delays_centi {
        Some(d) => d,
        None => vec![DEFAULT_DELAY_CENTI; n as usize],
    };

    sim_gpu_core::write_rgba_gif(
        &args.output,
        &frames_buf,
        dst_w as u16,
        dst_h as u16,
        &delays,
    )?;

    Ok(())
}
