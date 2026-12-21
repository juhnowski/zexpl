// build.rs
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/zeta_kernel.cu");
    let status = Command::new("nvcc")
        .args([
            "-O3",
            "-arch=sm_80",
            "--use_fast_math",
            "-Xcompiler",
            "-fPIC",
            "-shared",
            "cuda/zeta_kernel.cu",
            "-o",
            "libzeta_cuda.so",
        ])
        .status()
        .expect("Не удалось запустить nvcc. Проверьте CUDA в PATH.");

    assert!(status.success(), "Ошибка компиляции CUDA-ядра");
    println!("cargo:rustc-link-search=native=.");
    println!("cargo:rustc-link-lib=dylib=zeta_cuda");
}
