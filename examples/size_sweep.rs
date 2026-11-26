//! Size sweep: at what input length does the SIMD validator beat std?
//!
//! Compares `simdutf8::compat::from_utf8` against `core::str::from_utf8`
//! over a size sweep, with identical loop characteristics for both arms so
//! the *ratio* is meaningful even where absolute timings are noisy.
//!
//! The interesting use is measuring the SSE2-only crossover, which the
//! default build never reaches on an AVX2 machine because simdutf8 selects
//! its kernel at runtime. Forcing compile-time kernel selection requires
//! `--no-default-features` (no runtime detection):
//!
//! ```bash
//! # AVX2 kernel (default, runtime dispatch):
//! cargo run --release --example size_sweep
//! # SSE2-only kernel (compile-time selection):
//! RUSTFLAGS="-C target-feature=-sse4.2,-avx,-avx2,-avx512f" \
//!   cargo run --release --no-default-features --example size_sweep
//! ```
//!
//! Min-of-N is used because criterion medians on a virtualized host swing
//! by ±20% between runs, which is wider than the effect being measured.

use std::hint::black_box;
use std::time::Instant;

fn gen_ascii(n: usize, seed0: u64) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut seed = seed0;
    while v.len() < n {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.push(((seed >> 57) & 0x7F) as u8);
    }
    v.truncate(n);
    v
}

/// Multi-byte units with **identical 12-byte lengths** but different
/// lead-byte distributions, so rotating them per slot varies the content
/// (and therefore cache/page state) without changing the measured size.
const MULTIBYTE_UNITS: &[&str] = &[
    "你好世界", // CJK, three-byte leads
    "願い事叶", // CJK (Japanese), three-byte leads
    "αβγδεζ",   // Greek, two-byte leads
    "😀🚀💯",   // emoji, four-byte leads
];

fn gen_cjk(n: usize, slot: u64) -> Vec<u8> {
    let unit = MULTIBYTE_UNITS[(slot as usize) % MULTIBYTE_UNITS.len()].as_bytes();
    unit.repeat(n / unit.len())
}

/// Four buffers per size so the measured call is not loop-invariant (a
/// loop-invariant pure call is legal to hoist out of the timing loop, which
/// would silently measure an empty body).
fn buffers(content: &str, n: usize) -> Vec<Vec<u8>> {
    (0..4u64)
        .map(|i| match content {
            "ascii" => gen_ascii(n, 0x1234_5678_9ABC_DEF0 ^ (i.wrapping_mul(0x9E37_79B9))),
            _ => gen_cjk(n, i),
        })
        .collect()
}

fn min_ns<F: FnMut(&[u8])>(bufs: &[Vec<u8>], iters: u32, mut f: F) -> f64 {
    // `Instant::now()` resolution is ~20-50 ns on typical Linux, which is the
    // same order as a sub-64-byte validation. Timing one call per bracket
    // would therefore measure the clock, not the kernel — and the "parity at
    // small sizes" conclusion in the README rests on these rows. So tiny
    // buffers are timed K calls per bracket and divided by K.
    let k: u32 = if bufs[0].len() < 256 { 64 } else { 1 };
    for _ in 0..(iters / 4).max(2) {
        for b in bufs {
            f(b);
        }
    }
    let mut best = f64::INFINITY;
    for i in 0..iters {
        let b = &bufs[(i as usize) % bufs.len()];
        let t = Instant::now();
        for _ in 0..k {
            f(b);
        }
        let ns = t.elapsed().as_nanos() as f64 / f64::from(k);
        if ns < best {
            best = ns;
        }
    }
    best
}

fn main() {
    // Sizes are chosen around the region where the dispatch threshold
    // actually matters; 1 MB anchors the asymptotic throughput.
    let sizes = [
        16usize,
        32,
        48,
        64,
        96,
        128,
        192,
        256,
        512,
        1024,
        2048,
        4096,
        16 * 1024,
        64 * 1024,
        256 * 1024,
        1024 * 1024,
    ];
    println!("lower is better; speedup = std/simd (>1.0 means SIMD wins)");
    println!(
        "{:>9} {:>12} {:>12} {:>9} {:>9}",
        "size", "std", "simd", "speedup", "content"
    );
    for content in ["ascii", "cjk"] {
        for n in sizes {
            let bufs = buffers(content, n);
            let actual = bufs[0].len();
            let iters = if actual >= 64 * 1024 {
                40
            } else if actual >= 4096 {
                2000
            } else {
                50_000
            };
            let std_ns = min_ns(&bufs, iters, |b| {
                black_box(std::str::from_utf8(black_box(b)).is_ok());
            });
            let simd_ns = min_ns(&bufs, iters, |b| {
                black_box(simdutf8::compat::from_utf8(black_box(b)).is_ok());
            });
            println!(
                "{actual:>9} {std_ns:>12.1} {simd_ns:>12.1} {:>9.2} {content:>9}",
                std_ns / simd_ns
            );
        }
    }
}
