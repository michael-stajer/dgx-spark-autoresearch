use std::{env, path::PathBuf, process::Command};
fn main() {
    let home = PathBuf::from(env::var("CUDA_HOME").unwrap_or("/usr/local/cuda".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=csrc/qwen.cu");
    let status = Command::new(home.join("bin/nvcc"))
        .args([
            "-arch=sm_121",
            "-O3",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC",
            "-c",
            "csrc/qwen.cu",
            "-o",
        ])
        .arg(out.join("qwen.o"))
        .status()
        .expect("invoke CUDA 13 nvcc");
    assert!(status.success(), "GB10 CUDA compile failed");
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(out.join("libsq.a"))
            .arg(out.join("qwen.o"))
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        home.join("lib64").display()
    );
    for lib in ["static=sq", "dylib=cudart", "dylib=cublas", "dylib=stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
