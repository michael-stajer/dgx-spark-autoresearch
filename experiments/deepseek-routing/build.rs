use std::{path::PathBuf, process::Command};
fn main() {
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=csrc/routing.cu");
    assert!(
        Command::new("/usr/local/cuda/bin/nvcc")
            .args([
                "-arch=sm_121",
                "-O3",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-c",
                "csrc/routing.cu",
                "-o"
            ])
            .arg(out.join("routing.o"))
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("ar")
            .arg("crs")
            .arg(out.join("librouting.a"))
            .arg(out.join("routing.o"))
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    for lib in ["static=routing", "dylib=cudart", "dylib=stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
