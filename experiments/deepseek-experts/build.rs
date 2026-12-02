use std::{path::PathBuf, process::Command};
fn main() {
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=csrc/experts.cu");
    assert!(
        Command::new("/usr/local/cuda/bin/nvcc")
            .args([
                "-arch=sm_121",
                "-O3",
                "--fmad=false",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-c",
                "csrc/experts.cu",
                "-o"
            ])
            .arg(out.join("experts.o"))
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(out.join("libexperts.a"))
            .arg(out.join("experts.o"))
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    for lib in ["static=experts", "dylib=cudart", "dylib=stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
