use std::{path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=../deepseek-experts/csrc/experts.cu");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let source = PathBuf::from("../deepseek-experts/csrc/experts.cu");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    assert!(
        Command::new("/usr/local/cuda/bin/nvcc")
            .args([
                "-arch=sm_121",
                "-DSPARK_RESIDENT_ENABLED",
                "-O3",
                "--fmad=false",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-c"
            ])
            .arg(source)
            .arg("-o")
            .arg(out.join("native.o"))
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(out.join("libnative.a"))
            .arg(out.join("native.o"))
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    for lib in ["static=native", "dylib=cudart", "dylib=stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
