use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/roce_tp2.h");
    println!("cargo:rerun-if-changed=csrc/roce_tp2.c");
    println!("cargo:rerun-if-changed=csrc/v4_kernels.h");
    println!("cargo:rerun-if-changed=csrc/v4_kernels.cu");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".to_string());
    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_121a".to_string());

    let roce_obj = out_dir.join("roce_tp2.o");
    let status = Command::new(&cc)
        .args([
            "-O3",
            "-fPIC",
            "-I",
            "csrc",
            "-I",
            "/usr/local/cuda/include",
            "-c",
            "csrc/roce_tp2.c",
            "-o",
            roce_obj.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke gcc for roce_tp2.c");
    assert!(status.success(), "gcc failed on csrc/roce_tp2.c");

    let cu_obj = out_dir.join("v4_kernels.o");
    let status = Command::new(&nvcc)
        .args([
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-lineinfo",
            "-gencode",
            &format!("arch=compute_{},code={}", arch.trim_start_matches("sm_"), arch),
            "-Xcompiler",
            "-fPIC,-O3",
            "-I",
            "csrc",
            "-c",
            "csrc/v4_kernels.cu",
            "-o",
            cu_obj.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke nvcc for v4_kernels.cu");
    assert!(status.success(), "nvcc failed on csrc/v4_kernels.cu");

    let lib = out_dir.join("libds_v4_tp2_native.a");
    let status = Command::new("ar")
        .args([
            "rcs",
            lib.to_str().unwrap(),
            roce_obj.to_str().unwrap(),
            cu_obj.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=static=ds_v4_tp2_native");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=ibverbs");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=pthread");
}
