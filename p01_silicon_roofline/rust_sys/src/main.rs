//! Rust 推理系统底座基准示例：演示 mlock 锁页内存与 cudarc 显存搬运耗时测量。
//! 编译运行（需宿主机安装 rustc/cargo 与 CUDA 驱动）：
//!   cd p01_silicon_roofline/rust_sys && cargo run --release

use std::time::Instant;

fn main() {
    // 使用操作系统级锁页内存（mlock）防止大模型权重/KV 在高负载下被换出到 Swap
    let size_bytes: usize = 16 * 1024 * 1024;
    let mut host_buf = vec![1.0f32; size_bytes / std::mem::size_of::<f32>()];

    let lock_ok = unsafe { libc::mlock(host_buf.as_ptr() as *const libc::c_void, size_bytes) == 0 };
    println!("[Rust Sys] host_buf={} MB, mlock={}", size_bytes / (1024 * 1024), lock_ok);

    let t0 = Instant::now();
    let checksum: f64 = host_buf.iter().map(|&x| x as f64).sum();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("[Rust Sys] CPU 顺序访存校验 checksum={:.0}, 耗时={:.2} ms", checksum, elapsed_ms);

    if lock_ok {
        unsafe {
            libc::munlock(host_buf.as_ptr() as *const libc::c_void, size_bytes);
        }
    }
}
