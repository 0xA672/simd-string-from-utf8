//! Classification-based SWAR UTF-8 validator (simdjson-style, 64-bit words).
//!
//! The earlier ASCII-skip probe (`swar_probe.rs`) was a strawman: std already
//! owns that strategy. This is the real candidate — classify *every* byte into
//! a class (ASCII / continuation / 2-, 3-, 4-byte lead) with word-wide masks,
//! then check two things structurally:
//!
//! 1. continuation counts: the sequence of "bytes that must be continuations",
//!    derived by shifting the lead masks by 1/2/3 byte positions, must equal
//!    the actual continuation mask; and
//! 2. the four special second-byte constraints (E0 ≥ A0, ED ≤ 9F, F0 ≥ 90,
//!    F4 ≤ 8F), which inside the legal continuation range 0x80..=0xBF reduce to
//!    plain bit tests (bit 5 for the 3-byte case, bits 4|5 for the 4-byte case).
//!
//! Nothing here is shipped: the crate only takes a kernel that measures faster
//! than what it already has, so this example also validates the candidate
//! exhaustively against std before timing it.
//!
//! Run: `cargo run --release --example swar_classify`

use std::hint::black_box;
use std::time::Instant;

const HI: u64 = 0x8080_8080_8080_8080;
const ONES: u64 = 0x0101_0101_0101_0101;

/// High bit set in each byte that is zero.
#[inline(always)]
fn zero_bytes(x: u64) -> u64 {
    x.wrapping_sub(ONES) & !x & HI
}

/// High bit set in each byte that is non-zero.
#[inline(always)]
fn nonzero_bytes(x: u64) -> u64 {
    HI & !zero_bytes(x)
}

/// Continuation / lead expectations carried across a word boundary.
///
/// A lead byte in the last 1-3 byte positions of a word expects continuation
/// bytes that live in the *next* word, so the shifted masks have to be carried
/// rather than dropped.
#[derive(Default, Clone, Copy)]
struct Carries {
    cont: u64,
    must_bit5: u64,
    not_bit5: u64,
    must_bit45: u64,
    not_bit45: u64,
}

/// Validate one 8-byte word. `valid` has the high bit set for bytes that are
/// really part of the input (the tail word is zero-padded, and padding must not
/// be classified).
#[inline(always)]
fn step(b: u64, valid: u64, c: &mut Carries) -> bool {
    let v = valid & HI;

    // ASCII fast path. Classification below costs ~8 word-ops per 8 bytes,
    // which is more than std's entire ASCII loop spends — so a pure-ASCII word
    // must not pay for it. (Pending carries cannot survive here: an ASCII byte
    // where a continuation was expected is a structural error.)
    if b & v == 0 {
        if (c.cont | c.must_bit5 | c.not_bit5 | c.must_bit45 | c.not_bit45) != 0 {
            return false;
        }
        return true;
    }

    // --- classification (one high bit per matching byte) --------------------
    let ascii = zero_bytes(b & HI) & v;
    let cont = zero_bytes((b & 0xC0C0_C0C0_C0C0_C0C0) ^ 0x8080_8080_8080_8080) & v;
    let lead2 = zero_bytes((b & 0xE0E0_E0E0_E0E0_E0E0) ^ 0xC0C0_C0C0_C0C0_C0C0) & v;
    let lead3 = zero_bytes((b & 0xF0F0_F0F0_F0F0_F0F0) ^ 0xE0E0_E0E0_E0E0_E0E0) & v;
    let lead4 = zero_bytes((b & 0xF8F8_F8F8_F8F8_F8F8) ^ 0xF0F0_F0F0_F0F0_F0F0) & v;

    // Every byte must be exactly one class. This rejects 0xF5..=0xFF (5+ byte
    // leads) and any byte that is neither ASCII, continuation, nor a lead.
    if (ascii | cont | lead2 | lead3 | lead4) != v {
        return false;
    }

    // 0xC0 / 0xC1 are structurally 2-byte leads but always overlong, and
    // 0xF5..=0xF7 are structurally 4-byte leads but index past U+10FFFF. Both
    // classes share a shape with legal leads, so they need explicit rejection.
    //
    // 0xC0/0xC1 can be matched on a masked operand, which makes the test
    // *exact* rather than "exact up to bytes that cannot occur": `zero_bytes`
    // also flags a byte whenever a borrow crosses into it from a zero byte
    // below, so a plain `b ^ 0xC0` could raise a false positive on any 0x01
    // byte. Clearing bit 0 makes every operand byte even, and an even byte is
    // never 0x01, so no borrow chain can start. That is the same parity
    // argument that makes the classification masks above exact, and it costs
    // no extra ops (the `& 0xFE` is shareable with them via CSE).
    //
    // The SAME trick must NOT be applied to F5..=F7: `0xF4 & 0xFE == 0xF4`, so
    // masking collapses the *valid* lead F4 (U+100000..U+10FFFF, e.g.
    // `F4 80 80 80`) into the invalid F5 class and rejects valid input. The
    // exhaustive harness catches it, which is how this was found. Only the
    // pair {0xC0, 0xC1} collapses within one invalidity class; {F4..F7}
    // straddles the boundary, so F5 stays a full-byte compare.
    let c01 = zero_bytes((b & 0xFEFE_FEFE_FEFE_FEFE) ^ 0xC0C0_C0C0_C0C0_C0C0);
    // F6/F7 do share a masked operand; F5 does not (see above).
    let f567 = zero_bytes(b ^ 0xF5F5_F5F5_F5F5_F5F5)
        | zero_bytes((b & 0xFEFE_FEFE_FEFE_FEFE) ^ 0xF6F6_F6F6_F6F6_F6F6);
    if (c01 | f567) & v != 0 {
        return false;
    }

    // "byte i -> byte i+1" in a little-endian word is a left shift by 8. Go via
    // u128 so the byte that falls off byte 7 survives as a carry instead of
    // being lost; `within` keeps the positions inside this word, `spill` keeps
    // only the one that leaves it (plus any position that lands on padding,
    // which must stay visible so truncation at EOF is reported).
    let shift1 = |m: u64| -> u128 { (m as u128) << 8 };
    let within = |m: u64| -> u64 { (shift1(m) as u64) & HI };
    let spill =
        |m: u64| -> u64 { ((shift1(m) >> 64) as u64 | ((shift1(m) as u64) & HI & !v)) & HI };

    // --- continuation counts ------------------------------------------------
    let l234 = lead2 | lead3 | lead4;
    let l34 = lead3 | lead4;
    let expect = shift1(l234) | ((l34 as u128) << 16) | ((lead4 as u128) << 24);
    let expect_within = (expect as u64) & v;
    if (expect_within | c.cont) != cont {
        return false;
    }
    c.cont = ((expect >> 64) as u64 | ((expect as u64) & HI & !v)) & HI;

    // --- special second-byte constraints ------------------------------------
    // Inside the legal continuation range 0x80..=0xBF, ">= 0xA0" is exactly
    // "bit 5 set", and ">= 0x90" is exactly "bit 4 or bit 5 set" — so the four
    // special cases reduce to bit tests rather than range comparisons.
    // Bit 5 -> bit 7 by a shift rather than via `nonzero_bytes`: for a byte
    // whose *only* possible content in the mask is bit 5, "shift left 2" and
    // "non-zero" are the same predicate, and the shift needs no borrow
    // reasoning at all. `has_bit45` stays on `nonzero_bytes` — it is the OR of
    // two lanes (bit 4 -> bit 7 is shift 3), so it has no single shift form.
    let has_bit5 = ((b & 0x2020_2020_2020_2020) << 2) & v;
    let has_bit45 = nonzero_bytes(b & 0x3030_3030_3030_3030) & v;

    // These four match on the *full* byte, so unlike the masks above they can
    // raise a 0x01-borrow false positive (e.g. `b ^ 0xE0` yields 0x01 for an
    // `E1` byte sitting directly above an `E0` byte). That is harmless, and
    // deliberately NOT cleaned up: every false-positive byte is one of
    // C1/E1/EC/F1/F5/F6/F7 — all > 0xBF — so it can never occupy a validated
    // continuation position, and any adjacency that creates the borrow
    // (`E0 E1`, `ED EC`, `F0 F1`, `F4 F5`) is already invalid UTF-8 in every
    // role of those bytes. The flag therefore fires only on input that is
    // invalid anyway; valid input is never rejected. Masking with `lead3` /
    // `lead4` would *look* safer, fix nothing, and hide this argument from the
    // next reader.
    let e0 = zero_bytes(b ^ 0xE0E0_E0E0_E0E0_E0E0) & v; // 3B lead, 2nd >= A0
    let ed = zero_bytes(b ^ 0xEDED_EDED_EDED_EDED) & v; // 3B surrogate edge, 2nd <= 9F
    let f0 = zero_bytes(b ^ 0xF0F0_F0F0_F0F0_F0F0) & v; // 4B lead, 2nd >= 90
    let f4 = zero_bytes(b ^ 0xF4F4_F4F4_F4F4_F4F4) & v; // 4B edge, 2nd <= 8F

    // Positions inside this word are checked now; byte 0 comes from the carry.
    let must5 = c.must_bit5 | within(e0);
    let not5 = c.not_bit5 | within(ed);
    let must45 = c.must_bit45 | within(f0);
    let not45 = c.not_bit45 | within(f4);

    if (must5 & !has_bit5) != 0 || (not5 & has_bit5) != 0 {
        return false;
    }
    if (must45 & !has_bit45) != 0 || (not45 & has_bit45) != 0 {
        return false;
    }

    c.must_bit5 = spill(e0);
    c.not_bit5 = spill(ed);
    c.must_bit45 = spill(f0);
    c.not_bit45 = spill(f4);

    true
}

/// Validate `bytes` as UTF-8.
fn validate(bytes: &[u8]) -> bool {
    let mut c = Carries::default();
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        if !step(w, HI, &mut c) {
            return false;
        }
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        let mut valid = 0u64;
        for k in 0..rem.len() {
            valid |= 0x80u64 << (8 * k);
        }
        if !step(u64::from_le_bytes(buf), valid, &mut c) {
            return false;
        }
    }
    // Anything still pending expects bytes past the end: a truncated sequence.
    c.cont == 0 && c.must_bit5 == 0 && c.not_bit5 == 0 && c.must_bit45 == 0 && c.not_bit45 == 0
}

// ---------------------------------------------------------------------------
// Correctness: exhaustive where feasible, sampled where not.
// ---------------------------------------------------------------------------

fn check(bytes: &[u8], what: &str) -> Result<(), ()> {
    let ours = validate(bytes);
    let std_ok = std::str::from_utf8(bytes).is_ok();
    if ours != std_ok {
        println!("MISMATCH {what}: {bytes:x?} swar={ours} std={std_ok}",);
        return Err(());
    }
    Ok(())
}

fn exhaustive() -> Result<(), ()> {
    // All 0/1/2-byte sequences.
    check(&[], "empty").map_err(|_| ())?;
    for b0 in 0..=255u8 {
        check(&[b0], "len1")?;
        for b1 in 0..=255u8 {
            check(&[b0, b1], "len2")?;
        }
    }
    println!("exhaustive: all 1- and 2-byte sequences ok");

    // All 3-byte sequences (16.7M).
    for b0 in 0..=255u8 {
        for b1 in 0..=255u8 {
            for b2 in 0..=255u8 {
                check(&[b0, b1, b2], "len3")?;
            }
        }
    }
    println!("exhaustive: all 3-byte sequences ok");

    // 4-byte: every (b0, b1) pair with a sampled (b2, b3) — covers every lead
    // and every boundary continuation/bytestart value.
    let interesting = [
        0x00u8, 0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xAF, 0xBF, 0xC0, 0xFF,
    ];
    for b0 in 0..=255u8 {
        for b1 in 0..=255u8 {
            for &b2 in &interesting {
                for &b3 in &interesting {
                    check(&[b0, b1, b2, b3], "len4")?;
                }
            }
        }
    }
    println!("sampled: all 4-byte (b0,b1) pairs x 12x12 (b2,b3) ok");
    Ok(())
}

fn random_checks() -> Result<(), ()> {
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut buf = [0u8; 96];
    for _ in 0..200_000 {
        let len = (next() % 97) as usize;
        for slot in buf[..len].iter_mut() {
            // Bias towards UTF-8-ish bytes so multi-byte structure appears.
            let r = next();
            *slot = match r % 8 {
                0 => (r >> 8) as u8,
                1 => 0x80 | ((r >> 8) as u8 & 0x3F),
                2 => 0xC2 | ((r >> 8) as u8 & 0x1F),
                _ => (r >> 8) as u8 & 0x7F,
            };
        }
        check(&buf[..len], "random")?;
    }
    println!("random: 200k buffers of length 0..=96 ok");
    Ok(())
}

// ---------------------------------------------------------------------------
// Performance in the band the crate actually leaves to std.
// ---------------------------------------------------------------------------

fn gen_ascii(n: usize, seed0: u64) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut s = seed0;
    while v.len() < n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push(((s >> 57) & 0x7F) as u8);
    }
    v.truncate(n);
    v
}

const MULTIBYTE_UNITS: &[&str] = &["你好世界", "願い事叶", "αβγδεζ", "😀🚀💯"];

fn gen_multi(n: usize, slot: u64) -> Vec<u8> {
    let unit = MULTIBYTE_UNITS[(slot as usize) % MULTIBYTE_UNITS.len()].as_bytes();
    unit.repeat(n / unit.len())
}

fn min_ns<F: FnMut(&[u8]) -> bool>(bufs: &[Vec<u8>], iters: u32, mut f: F) -> f64 {
    // Timer resolution exceeds the work in this band, so batch K calls.
    const K: u32 = 128;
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

fn bench() {
    println!("\nband: 16-64 B. lower is better; std/swar > 1.00 means SWAR wins");
    println!(
        "{:>6} {:>6} {:>10} {:>10} {:>10}",
        "size", "kind", "std", "swar", "std/swar"
    );
    for kind in ["ascii", "cjk"] {
        for n in [16usize, 24, 32, 48, 64] {
            let bufs: Vec<Vec<u8>> = (0..4u64)
                .map(|slot| match kind {
                    "ascii" => gen_ascii(n, 0x1234_5678_9ABC_DEF0 ^ slot.wrapping_mul(0x9E37_79B9)),
                    _ => gen_multi(n, slot),
                })
                .collect();
            let actual = bufs[0].len();
            let std_ns = min_ns(&bufs, 4000, |b| std::str::from_utf8(b).is_ok());
            let swar_ns = min_ns(&bufs, 4000, validate);
            for b in &bufs {
                assert_eq!(
                    validate(b),
                    std::str::from_utf8(b).is_ok(),
                    "verdict mismatch in bench buffer"
                );
            }
            println!(
                "{actual:>6} {kind:>6} {std_ns:>10.2} {swar_ns:>10.2} {:>10.2}",
                std_ns / swar_ns
            );
        }
    }
}

fn main() {
    if exhaustive().is_err() {
        std::process::exit(1);
    }
    if random_checks().is_err() {
        std::process::exit(1);
    }
    bench();
}
