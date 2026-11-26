//! Probe: can a hand-rolled SWAR validator beat `std` in the 16–64 B band?
//!
//! The proposal was a third dispatcher tier — "SWAR operates on packed `u64`
//! words with no prologue, so it should beat both std's scalar state machine
//! and SIMD's fixed setup cost below `MIN_SIMD_LEN`".
//!
//! This measures the only cheap SWAR strategy that exists for UTF-8: classify
//! 8 bytes at a time with a word-wide ASCII test, and step byte-by-byte only
//! where the word is not pure ASCII. That is *also* exactly what std's
//! validator does internally (its `run_utf8_validation` word-ASCII fast path),
//! except std gets it inlined into `from_utf8` with no call boundary at all.
//!
//! Run: `cargo run --release --example swar_probe`
//!
//! Result recorded in the README: no tier, because the premise is wrong —
//! std already *is* the SWAR path in this band, so a third tier can only add
//! a call boundary. (`swar_ascii_check` is the absolute floor any validator
//! could reach on pure ASCII; even it is not meaningfully faster.)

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

/// 12-byte multi-byte units with different lead-byte distributions, rotated per
/// slot so the four probe buffers differ in content (and cache/page state) while
/// keeping the measured size identical.
const MULTIBYTE_UNITS: &[&str] = &["你好世界", "願い事叶", "αβγδεζ", "😀🚀💯"];

fn gen_cjk(n: usize, slot: u64) -> Vec<u8> {
    let unit = MULTIBYTE_UNITS[(slot as usize) % MULTIBYTE_UNITS.len()].as_bytes();
    unit.repeat(n / unit.len())
}

/// Validate one multi-byte sequence starting at `i`; return the index of the
/// next sequence start, or `None` if the bytes at `i` are not valid UTF-8.
#[inline]
fn step(bytes: &[u8], i: usize) -> Option<usize> {
    let b0 = bytes[i];
    if b0 < 0x80 {
        return Some(i + 1);
    }
    let (len, min2, max2) = match b0 {
        0xC2..=0xDF => (2, 0x80, 0xBF),
        0xE0 => (3, 0xA0, 0xBF),
        0xE1..=0xEC | 0xEE..=0xEF => (3, 0x80, 0xBF),
        0xED => (3, 0x80, 0x9F),
        0xF0 => (4, 0x90, 0xBF),
        0xF1..=0xF3 => (4, 0x80, 0xBF),
        0xF4 => (4, 0x80, 0x8F),
        _ => return None,
    };
    if i + len > bytes.len() {
        return None;
    }
    let b1 = bytes[i + 1];
    if b1 < min2 || b1 > max2 {
        return None;
    }
    for k in 2..len {
        if !(0x80..=0xBF).contains(&bytes[i + k]) {
            return None;
        }
    }
    Some(i + len)
}

/// The SWAR candidate: 8-byte ASCII skip, scalar step otherwise.
fn swar_validate(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        if word & 0x8080_8080_8080_8080 == 0 {
            i += 8;
            continue;
        }
        match step(bytes, i) {
            Some(next) => i = next,
            None => return false,
        }
    }
    while i < bytes.len() {
        match step(bytes, i) {
            Some(next) => i = next,
            None => return false,
        }
    }
    true
}

/// Absolute floor for any validator on pure ASCII: one word-wide AND per 8 B,
/// no per-byte work, no error reporting. If a real validator cannot get close
/// to this, there is no headroom to win.
fn swar_ascii_check(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        if word & 0x8080_8080_8080_8080 != 0 {
            return false;
        }
        i += 8;
    }
    bytes[i..].iter().all(|b| *b < 0x80)
}

fn min_ns<F: FnMut(&[u8]) -> bool>(bufs: &[Vec<u8>], iters: u32, mut f: F) -> f64 {
    // Timer resolution (~20-50 ns) exceeds the work in this band, so time K
    // calls per bracket and divide.
    const K: u32 = 64;
    for _ in 0..(iters / 4).max(2) {
        for b in bufs {
            f(b);
        }
    }
    let mut best = f64::INFINITY;
    for i in 0..iters {
        let b = &bufs[(i as usize) % bufs.len()];
        let t = Instant::now();
        for _ in 0..K {
            black_box(f(black_box(b)));
        }
        let ns = t.elapsed().as_nanos() as f64 / f64::from(K);
        if ns < best {
            best = ns;
        }
    }
    best
}

fn main() {
    println!("band: 16-64 B (below MIN_SIMD_LEN). lower is better; \">1.00x\" = candidate wins");
    println!(
        "{:>10} {:>6} {:>10} {:>10} {:>10} {:>12}",
        "size", "kind", "std", "swar", "asciifloor", "std/swar"
    );
    for content in ["ascii", "cjk"] {
        for n in [16usize, 24, 32, 48, 64] {
            let bufs: Vec<Vec<u8>> = (0..4u64)
                .map(|i| match content {
                    "ascii" => gen_ascii(n, 0x1234_5678_9ABC_DEF0 ^ i.wrapping_mul(0x9E37_79B9)),
                    _ => gen_cjk(n, i),
                })
                .collect();
            let actual = bufs[0].len();

            let std_ns = min_ns(&bufs, 20_000, |b| std::str::from_utf8(b).is_ok());
            let swar_ns = min_ns(&bufs, 20_000, swar_validate);
            let floor_ns = min_ns(&bufs, 20_000, swar_ascii_check);

            // Sanity: the candidate must agree with std on every buffer.
            for b in &bufs {
                assert_eq!(
                    swar_validate(b),
                    std::str::from_utf8(b).is_ok(),
                    "swar/std verdict mismatch on {content} {actual} B"
                );
            }

            println!(
                "{actual:>10} {content:>6} {std_ns:>10.2} {swar_ns:>10.2} {floor_ns:>10.2} {:>12.2}",
                std_ns / swar_ns
            );
        }
    }
}
