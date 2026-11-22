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

fn gen_ascii(n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    while v.len() < n {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.push(((seed >> 57) & 0x7F) as u8);
    }
    v.truncate(n);
    v
}

fn gen_cjk(n: usize) -> Vec<u8> {
    "你好世界".as_bytes().repeat(n / 12)
}

fn gen_emoji(n: usize) -> Vec<u8> {
    "😀🚀💯🦀".as_bytes().repeat(n / 16)
}

fn gen_mixed(n: usize) -> Vec<u8> {
    let unit: &[u8] = r#"{"k":"你好","e":"😀","n":1},"#.as_bytes();
    unit.repeat(n / unit.len())
}

fn gen_invalid_at(n: usize, ratio: f64) -> Vec<u8> {
    let mut v = gen_cjk(n.max(1));
    if !v.is_empty() {
        let pos = ((v.len() as f64 * ratio) as usize).min(v.len() - 1);
        v[pos] = 0xFF;
    }
    v
}

fn min_ns<F: FnMut()>(mut f: F, iters: u32) -> f64 {
    let mut best = f64::INFINITY;
    // Warm up so the first (cold) iteration never wins the minimum.
    for _ in 0..(iters / 4).max(2) {
        f();
    }
    for _ in 0..iters {
        let t = Instant::now();
        f();
        let ns = t.elapsed().as_nanos() as f64;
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
    );
    let compat = min_ns(
        || {
            black_box(simdutf8::compat::from_utf8(black_box(buf)).is_ok());
        },
        iters,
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

fn main() {
    const MB: usize = 1024 * 1024;
    let cases: Vec<(&str, Vec<u8>, u32)> = vec![
        ("ascii 256B", gen_ascii(256), 20_000),
        ("cjk 256B", gen_cjk(256), 20_000),
        ("ascii 4KB", gen_ascii(4096), 20_000),
        ("cjk 4KB", gen_cjk(4096), 20_000),
        ("emoji 4KB", gen_emoji(4096), 20_000),
        ("ascii 1MB", gen_ascii(MB), 60),
        ("cjk 1MB", gen_cjk(MB), 60),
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
}
