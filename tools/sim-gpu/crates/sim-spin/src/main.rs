use std::f32::consts::TAU;
use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/spin.ptx"));
const DEFAULT_FRAMES: u32 = 32;
const DEFAULT_DELAY_CENTI: u16 = 5;

#[derive(Clone, Copy)]
enum Direction {
    Cw,
    Ccw,
}

impl Direction {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "cw" => Ok(Self::Cw),
            "ccw" => Ok(Self::Ccw),
            other => Err(anyhow!("unknown direction `{other}` — expected: cw, ccw")),
        }
    }

    fn sign(self) -> f32 {
        match self {
            Self::Cw => 1.0,
            Self::Ccw => -1.0,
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
    let mut direction = Direction::Cw;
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
    let n = sim_gpu_core::resolve_frame_count(&input, args.frames, DEFAULT_FRAMES)?;
    let src_frames = input.frames.len() as u32;
    let src_w = input.width;
    let src_h = input.height;
    let dst_w = src_w;
    let dst_h = src_h;
    let frame_bytes = (src_w as usize) * (src_h as usize) * 4;
    let src_concat = sim_gpu_core::concat_frames(&input);

    let ctx = CudaContext::new(0).context("creating CUDA context on device 0")?;
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(PTX))?;
    let f = module
        .load_function("spin_kernel")
        .context("loading spin_kernel from PTX")?;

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

    let angle_per_frame = args.direction.sign() * TAU / n as f32;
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
    launch.arg(&angle_per_frame);
    launch.arg(&src_frames_i);
    unsafe { launch.launch(cfg)? };

    let frames_buf = stream.clone_dtoh(&dst_gpu)?;
    if args.output.is_dir() {
        return sim_gpu_core::write_frame_directory(&args.output, &frames_buf, dst_w, dst_h);
    }
    let delays = sim_gpu_core::output_delays(&input, n as usize, DEFAULT_DELAY_CENTI);
    sim_gpu_core::write_rgba_gif(
        &args.output,
        &frames_buf,
        dst_w as u16,
        dst_h as u16,
        &delays,
    )?;

    Ok(())
}
