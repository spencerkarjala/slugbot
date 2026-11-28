"""Compare the optional CUDA delegate with the stock .sim magik pipeline."""
import argparse
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
from time import perf_counter


def magick(*args, env=None):
    return subprocess.run(["magick", *args], capture_output=True, check=True, env=env)


def render(source, target, scale, env, gpu):
    start = perf_counter()
    shrink = f"%[fx:max(1,floor(w/2))]x%[fx:max(1,floor(h/2))]+{int(scale / 2)}+0!"
    grow = f"%[fx:floor(w*1.5)]x%[fx:floor(h*1.5)]+{scale:g}+0!"
    frames = ["-coalesce"] if source.suffix == ".gif" else []
    effect = ["-process", f"slugmagik {scale:g}"] if gpu else [
        "-liquid-rescale", shrink, "-liquid-rescale", grow]
    p = magick(source, *frames, "-auto-orient", "-set", "option:magik-original-size",
               "%wx%h!", "-resize", "800x800>", *effect, "-resize", "%[option:magik-original-size]",
               "+repage", target, env=env)
    return perf_counter() - start, p.stderr.decode()


def compare(cpu, gpu):
    # Compare every decoded sample, including hidden RGB in transparent PNGs.
    frames = ["-coalesce"] if cpu.suffix == ".gif" else []
    def decode(path):
        metadata = magick("identify", "-format", "%wx%h %g %T %D\n", path).stdout
        loops = re.findall(rb"Iterations: (\d+)", magick("identify", "-verbose", path).stdout)
        rgba = magick(path, *frames, "-depth", "16", "rgba:-").stdout
        return metadata, loops, rgba
    a, b = decode(cpu), decode(gpu)
    if a[:2] != b[:2] or len(a[2]) != len(b[2]):
        raise ValueError(f"{cpu.name}: frame dimensions, timing, disposal or loop count differ")
    if a[2] != b[2]:
        count = sum(a[2][i:i+8] != b[2][i:i+8] for i in range(0, len(a[2]), 8))
        raise ValueError(f"{cpu.name}: {count} decoded pixels differ")


def make_fixtures(root):
    def make(name, *args):
        magick(*args, root / name)
        return root / name

    noise = make("odd-16bit.png", "-seed", "103", "-size", "129x93", "plasma:fractal",
                 "-depth", "16")
    alpha = make("alpha.png", noise, "-alpha", "set", "-channel", "A", "-fx",
                 "(i%7)/6", "+channel")
    alpha_frames = make("alpha-frames.miff", alpha, "(", alpha, "-flop", ")")
    flat = make("ties.png", "-size", "83x67", "pattern:checkerboard")
    near = make("near-ties.png", "-size", "131x89", "xc:", "-fx",
                "0.5+((i*j)%5)/65535", "-depth", "16")
    wide = make("over-cap.png", "-seed", "4", "-size", "1051x123", "plasma:fractal")
    # Optimization stores partial frames, so coalescing, frame order and disposal
    # all affect parity when this animation is split across batches.
    frames = []
    for i in range(9):
        x = 3 + 7 * i
        frames.extend(["(", "-size", "89x47", "xc:none", "-fill", "navy",
                       "-draw", "rectangle 2,2 84,42", "-fill", "gold",
                       "-draw", f"rectangle {x},8 {x+7},23", "-set", "delay", str(7+i), ")"])
    animated = make("patches.gif", *frames, "-loop", "3", "-layers", "Optimize")
    jpeg = make("photo.jpg", noise, "-quality", "89")
    return [noise, alpha, alpha_frames, flat, near, wide, animated, jpeg]


def check_frame_budget(root, src, cpu_env, gpu_env):
    # Substitute only the available byte count so a small GIF can exercise the
    # budget boundary on any GPU. The allocations and seam passes are real.
    probe = root / "budget.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", probe], check=True,
                   input=b"#include <stddef.h>\nsize_t magik_cuda_budget(void) { return 1120 * 1024; }\n")
    reference = root / "reference.gif"
    render(src, reference, 2, cpu_env, False)
    for preload, expected in [(None, [9]), (probe, [4, 4, 1])]:
        env = dict(gpu_env, MAGICK_THREAD_LIMIT="1")
        if preload:
            env["LD_PRELOAD"] = str(preload)
        out = root / "batched.gif"
        _, log = render(src, out, 2, env, True)
        batches = [int(n) for n in re.findall(r"sim-magik batch: (\d+) frames", log)]
        kernels = [int(n) for n in re.findall(r"CUDA: (\d+) frames in one carving kernel", log)]
        if batches != expected or kernels != expected:
            raise ValueError(f"unexpected CUDA batches or kernel launches: {log}")
        compare(reference, out)
    print("nine-frame GIF: one batch and forced 4/4/1 batches match the CPU output", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delegate", type=Path,
                        default=Path(__file__).resolve().parents[1] / "target" / "magik-cuda")
    parser.add_argument("--bench", action="store_true", help="time representative requests")
    args = parser.parse_args()
    if not (args.delegate / "liblqr-1.so.0").is_file():
        parser.error("build the CUDA delegate first")

    cpu_env = dict(os.environ, MAGICK_OCL_DEVICE="false", SLUGBOT_MAGIK_CUDA_TRACE="1")
    old_path = cpu_env.get("LD_LIBRARY_PATH")
    gpu_env = dict(cpu_env, SLUGBOT_MAGIK_CUDA_TRACE="1", MAGICK_FILTER_MODULE_PATH=str(args.delegate.resolve()),
                   LD_LIBRARY_PATH=str(args.delegate.resolve()) + (":" + old_path if old_path else ""))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        def trial(src, scale, repetitions, passes_per_frame=4):
            timings = {"cpu": [], "gpu": []}
            outputs = {key: root / (key + src.suffix) for key in timings}
            frames = len(magick("identify", "-format", "%w\n", src).stdout.splitlines())
            for i in range(repetitions):
                for key in (("cpu", "gpu") if i % 2 == 0 else ("gpu", "cpu")):
                    elapsed, log = render(src, outputs[key], scale, cpu_env if key == "cpu" else gpu_env, key == "gpu")
                    if key == "gpu":
                        passes = re.findall(r"sim-magik CUDA: \d+x\d+, \d+ seams", log)
                        fused = sum(map(int, re.findall(r"CUDA: (\d+) frames in one carving kernel", log)))
                        if len(passes) != passes_per_frame * (frames - fused):
                            raise RuntimeError(f"expected {passes_per_frame} GPU passes per frame: {log}")
                    elif "sim-magik CUDA:" in log:
                        raise RuntimeError("reference process loaded the experimental delegate")
                    timings[key].append(elapsed)
            compare(outputs["cpu"], outputs["gpu"])
            print(f"{src.name} scale {scale:g}: exact, "
                  f"CPU {median(timings['cpu']):.3f}s, GPU {median(timings['gpu']):.3f}s", flush=True)

        for src in make_fixtures(root):
            for scale in (1, 2, 4.5, 10):
                trial(src, scale, 1)
        check_frame_budget(root, root / "patches.gif", cpu_env, gpu_env)
        thin = root / "thin.png"
        magick("-size", "1x31", "gradient:", thin)
        trial(thin, 2, 1, passes_per_frame=0)
        if args.bench:
            for side in (512, 800):
                src = root / f"still-{side}.png"
                magick("-size", f"{side}x{side}", "-seed", "89", "plasma:fractal", src)
                trial(src, 2, 3)
                if side == 800:
                    trial(src, 10, 3)
            src = root / "8-frames.gif"
            magick("-delay", "9", "-size", "256x256", "-seed", "123",
                   *(["plasma:fractal"] * 8), "-loop", "0", src)
            trial(src, 2, 3)


if __name__ == "__main__":
    main()
