//! A/B `simdutf8::basic` against `simdutf8::compat` on identical buffers.
//!
//! This is the measurement behind the `compat`-tier choice documented on
//! [`simd_string_from_utf8`]'s `from_utf8` path — namely why that path
//! validates with the `compat` tier even though it discards the error
//! position:
//!
//! * on **valid** input the two tiers are within a few percent of each
//!   other, and
//! * on **invalid** input `compat` fails early, so it is dramatically
//!   faster the earlier the first bad byte is.
//!
//! Run it with `cargo run --release --example tier_compare`.
//!
//! Min-of-N is used deliberately: criterion medians on a virtualized host
//! swing by ±20% between runs, which is enough to hide (or invent) the
//! few-percent difference on the valid path. Taking the minimum of many
//! iterations rejects steal-time and scheduling noise.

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

/// 12-byte multi-byte units with different lead-byte distributions; rotating
/// them per slot varies content without changing the measured size.
const MULTIBYTE_UNITS: &[&str] = &["你好世界", "願い事叶", "αβγδεζ", "😀🚀💯"];

fn gen_cjk(n: usize, slot: u64) -> Vec<u8> {
    let unit = MULTIBYTE_UNITS[(slot as usize) % MULTIBYTE_UNITS.len()].as_bytes();
    unit.repeat(n / unit.len())
}

fn gen_emoji(n: usize) -> Vec<u8> {
    "😀🚀💯🦀".as_bytes().repeat(n / 16)
}

fn gen_mixed(n: usize) -> Vec<u8> {
    let unit: &[u8] = r#"{"k":"你好","e":"😀","n":1},"#.as_bytes();
    unit.repeat(n / unit.len())
}

fn gen_invalid_at(n: usize, ratio: f64) -> Vec<u8> {
    let mut v = gen_cjk(n.max(1), 0);
    if !v.is_empty() {
        let pos = ((v.len() as f64 * ratio) as usize).min(v.len() - 1);
        v[pos] = 0xFF;
    }
    v
}

/// Min-of-N of one call, batching small inputs so timer resolution
/// (~20-50 ns) does not dominate.
///
/// Batching matters for the rows that feed the tier decision: a 256 B
/// validation is the same order of magnitude as `Instant::now()`'s own
/// resolution, so an unbatched timing there is a quantized lattice point
/// rather than a measurement. `min_over` already batches; this is the single
/// -buffer equivalent used by `report()`.
fn min_ns<F: FnMut()>(mut f: F, iters: u32, len: usize) -> f64 {
    let k: u32 = if len < 256 { 32 } else { 1 };
    let mut best = f64::INFINITY;
    // Warm up so the first (cold) iteration never wins the minimum.
    for _ in 0..(iters / 4).max(2) {
        f();
    }
    for _ in 0..iters {
        let t = Instant::now();
        for _ in 0..k {
            f();
        }
        let ns = t.elapsed().as_nanos() as f64 / f64::from(k);
        if ns < best {
            best = ns;
        }
    }
    best
}

fn report(label: &str, buf: &[u8], iters: u32) {
    let basic = min_ns(
        || {
            black_box(simdutf8::basic::from_utf8(black_box(buf)).is_ok());
        },
        iters,
        buf.len(),
    );
    let compat = min_ns(
        || {
            black_box(simdutf8::compat::from_utf8(black_box(buf)).is_ok());
        },
        iters,
        buf.len(),
    );
    let valid = std::str::from_utf8(buf).is_ok();
    println!(
        "{label:22} {:>5} basic {:>9.1} ns {:>9.1} GB/s | compat {:>9.1} ns | compat/basic {:>6.2}x",
        if valid { "valid" } else { "INVAL" },
        basic,
        buf.len() as f64 / basic,
        compat,
        compat / basic,
    );
}

/// Sweep `basic` vs `compat` across input sizes.
///
/// The hypothesis under test: `basic` is 0-5% faster on valid input, and its
/// "no fail-early" penalty is bounded by the buffer size — so below some
/// threshold `T` a `basic`-first accept path for the position-discarding APIs
/// might be a net win. Adoption criterion (set before measuring): a stable
/// >= 2% `compat/basic` ratio across at least three consecutive size bands.
///
/// The `invalid@1%` rows exist because the decision cannot be made from valid
/// data alone: `compat` fails early and `basic` scans the whole buffer, so the
/// crossover for reject-heavy callers sits somewhere else entirely. Measuring
/// only "valid input" is what made the original table look like a pure
/// throughput question.
fn size_sweep() {
    println!("\n=== tier x size sweep (valid input, plus invalid@1%) ===");
    println!(
        "{:>9} {:>6} {:>11} {:>11} {:>8}",
        "size", "kind", "basic", "compat", "c/b"
    );
    const SIZES: &[usize] = &[
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16 * 1024,
        64 * 1024,
        256 * 1024,
        1024 * 1024,
    ];
    for &n in SIZES {
        // Four buffers per size so the measured call is not loop-invariant.
        for kind in ["ascii", "cjk", "invalid@1%"] {
            let bufs: Vec<Vec<u8>> = (0..4u64)
                .map(|slot| match kind {
                    "ascii" => gen_ascii(n, 0x1234_5678_9ABC_DEF0 ^ slot.wrapping_mul(0x9E37_79B9)),
                    // Vary the plant position per slot so the buffers stay
                    // distinct (the rotation exists to defeat loop-invariance)
                    // while every one of them fails at ~1% into the buffer —
                    // i.e. `compat` fails early and `basic` does not.
                    "invalid@1%" => gen_invalid_at(n, 0.01 + 0.01 * slot as f64),
                    _ => gen_cjk(n, slot),
                })
                .collect();
            let actual = bufs[0].len();
            let iters: u32 = if actual >= 256 * 1024 {
                30
            } else if actual >= 8192 {
                400
            } else {
                5000
            };

            let basic = min_over(&bufs, iters, |b| {
                black_box(simdutf8::basic::from_utf8(black_box(b)).is_ok());
            });
            let compat = min_over(&bufs, iters, |b| {
                black_box(simdutf8::compat::from_utf8(black_box(b)).is_ok());
            });
            println!(
                "{actual:>9} {kind:>6} {basic:>11.1} {compat:>11.1} {:>8.3}",
                compat / basic
            );
        }
    }
}

/// Min-of-N over a rotating buffer set, batching small inputs so timer
/// resolution (~20-50 ns) does not dominate.
fn min_over<F: FnMut(&[u8])>(bufs: &[Vec<u8>], iters: u32, mut f: F) -> f64 {
    let k: u32 = if bufs[0].len() < 256 { 32 } else { 1 };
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
    const MB: usize = 1024 * 1024;
    let cases: Vec<(&str, Vec<u8>, u32)> = vec![
        ("ascii 256B", gen_ascii(256, 1), 20_000),
        ("cjk 256B", gen_cjk(256, 0), 20_000),
        ("ascii 4KB", gen_ascii(4096, 2), 20_000),
        ("cjk 4KB", gen_cjk(4096, 1), 20_000),
        ("emoji 4KB", gen_emoji(4096), 20_000),
        ("ascii 1MB", gen_ascii(MB, 3), 60),
        ("cjk 1MB", gen_cjk(MB, 2), 60),
        ("emoji 1MB", gen_emoji(MB), 60),
        ("mixed 1MB", gen_mixed(MB), 60),
        ("invalid@1% 1MB", gen_invalid_at(MB, 0.01), 60),
        ("invalid@50% 1MB", gen_invalid_at(MB, 0.50), 60),
        ("invalid@99% 1MB", gen_invalid_at(MB, 0.99), 60),
    ];
    println!("min-of-N; lower is better. compat/basic > 1.0 means `basic` is faster.\n");
    for (label, buf, iters) in &cases {
        report(label, buf, *iters);
    }
    size_sweep();
}
