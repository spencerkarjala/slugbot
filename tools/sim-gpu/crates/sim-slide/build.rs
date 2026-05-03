use std::path::PathBuf;
use std::process::Command;

fn main() {
    let kernel = "kernels/slide.cu";
    println!("cargo:rerun-if-changed={kernel}");

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let ptx_out = out_dir.join("slide.ptx");

    let status = Command::new("nvcc")
        .args(["--ptx", kernel, "-o"])
        .arg(&ptx_out)
        .status()
        .expect("failed to invoke nvcc — is the CUDA toolkit installed and on PATH?");
    assert!(status.success(), "nvcc failed to build {kernel}");
}
