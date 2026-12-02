use criterion::{black_box, BatchSize, Criterion, Throughput};
use simd_string_from_utf8::{
    from_utf8, from_utf8_simd, from_utf8_slice, from_utf8_slice_simd_single_pass, from_utf8_std,
    from_utf8_with_threshold,
};

/// Generate exactly `n` bytes of valid ASCII.
///
/// Uses xorshift64 (period 2^64-1) rather than an LCG, and takes 7 bits per
/// byte so the output is uniform in `0..0x80` without low-bit periodicity.
/// Every byte is < 0x80, so a pure single-byte stream can never form a
/// multi-byte sequence: the buffer is always valid UTF-8.
///
/// Emits one 8-byte word per xorshift step (masking each of the 8 lanes to 7
/// bits). The previous version pushed one masked byte per step, which made the
/// 1 MB rows ~1 M iterations of five dependent ops — pure generator cost, paid
/// once per registered bench row but multiplied across the whole matrix. The
/// byte stream is therefore different from the one behind earlier published
/// numbers; the distribution is identical, and the README already says to
/// trust the direction, not the last digit.
fn gen_ascii(n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    while v.len() + 8 <= n {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // 0x7F in every lane: eight uniform 7-bit bytes, no per-byte push.
        let word = seed & 0x7F7F_7F7F_7F7F_7F7F;
        v.extend_from_slice(&word.to_le_bytes());
    }
    while v.len() < n {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        v.push(((seed >> 57) & 0x7F) as u8);
    }
    v
}

/// Generate approximately `n` bytes of CJK, floored to whole characters.
///
/// The unit "你好世界" is 12 bytes. The result length is `n / 12 * 12`,
/// which may be less than `n`. This is intentional: the bench reports
/// `Throughput::Bytes` from the *actual* buffer, not the nominal size.
fn gen_cjk(n: usize) -> Vec<u8> {
    let unit: &[u8] = "你好世界".as_bytes();
    let reps = n / unit.len();
    unit.repeat(reps)
}

/// Generate exactly `n` bytes of CJK-dense content.
///
/// `gen_cjk` floors to whole 12-byte units, which yields an **empty** buffer
/// for `n < 12`. That is harmless in the size matrix (which reports the actual
/// length through `Throughput::Bytes`), but fatal in the short-input sweep,
/// where the row label *is* the claim being made — `cjk_4B` was benchmarking
/// `from_utf8(vec![])` while claiming 4 bytes, and `assert_valid` happily
/// agreed because an empty buffer is valid UTF-8.
///
/// This fills whole 3-byte characters and pads the 0-2 byte remainder with
/// ASCII, so the buffer is exactly `n` bytes and still valid UTF-8. Density is
/// therefore "all multi-byte except the last 0-2 bytes", which is documented
/// here rather than left implicit.
fn gen_cjk_exact(n: usize) -> Vec<u8> {
    let unit: &[u8] = "你".as_bytes(); // 3 bytes per character
    let mut v = unit.repeat(n / 3);
    v.resize(n, b'a');
    v
}

/// Generate approximately `n` bytes of emoji, floored to whole characters.
///
/// The unit "😀🚀💯🦀" is 16 bytes. The result length is `n / 16 * 16`.
fn gen_emoji(n: usize) -> Vec<u8> {
    let unit: &[u8] = "😀🚀💯🦀".as_bytes();
    let reps = n / unit.len();
    unit.repeat(reps)
}

/// Generate approximately `n` bytes of realistic mixed content.
///
/// Modeled on JSON-shaped text: mostly ASCII syntax and keys, with
/// multi-byte values every few dozen bytes. Real workloads look like this,
/// and the SIMD win depends strongly on multi-byte density, so a pure-ASCII
/// and a pure-CJK row alone cannot tell you what to expect.
///
/// The unit is 32 bytes: 22 ASCII, 6 CJK (2 chars, 3 bytes each) and 4 emoji
/// (1 char, 4 bytes) — roughly a third multi-byte, which is what makes this
/// row interesting.
fn gen_mixed(n: usize) -> Vec<u8> {
    let unit: &[u8] = r#"{"k":"你好","e":"😀","n":1},"#.as_bytes();
    let reps = n / unit.len();
    unit.repeat(reps)
}

/// Generate `n` bytes of CJK content with `0xFF` planted at `ratio` of the
/// way through.
///
/// `0xFF` is invalid in *every* position (neither a valid lead byte nor a
/// valid continuation byte), so the buffer is invalid for any `n >= 1`.
/// Varying `ratio` quantifies the cost of the std fallback pass as a
/// function of *where* the error sits: an early error lets a fail-early
/// validator bail immediately, a late one does not.
///
/// Below 12 bytes [`gen_cjk`] floors to zero whole characters and returns an
/// **empty** buffer, which has no byte to plant `0xFF` in — the old code then
/// returned that empty (and therefore *valid*) buffer under a label promising
/// invalid content, so `assert_invalid` would panic in `buffer_for`. The
/// `gen_cjk_exact` fallback keeps the row exact-length and genuinely invalid;
/// every current call site is `n >= 16`, so this only guards future rows.
fn gen_invalid_at(n: usize, ratio: f64) -> Vec<u8> {
    let n = n.max(1);
    let mut v = if n < 12 { gen_cjk_exact(n) } else { gen_cjk(n) };
    debug_assert!(!v.is_empty(), "an invalid row must have a byte to corrupt");
    let pos = ((v.len() as f64 * ratio) as usize).min(v.len() - 1);
    v[pos] = 0xFF;
    v
}

/// Panics if `v` is not valid UTF-8.
///
/// Run this **once per generated buffer, outside the timed region**, so a
/// generator bug crashes the bench instead of silently measuring the wrong
/// content. It must never be called from inside a `bench_function` closure.
fn assert_valid(v: &[u8]) {
    assert!(
        std::str::from_utf8(v).is_ok(),
        "generator produced invalid UTF-8 for a row expected to be valid"
    );
}

/// Panics if `v` is valid UTF-8. Same rule as [`assert_valid`]: outside the
/// timed region only.
fn assert_invalid(v: &[u8]) {
    assert!(
        std::str::from_utf8(v).is_err(),
        "generator produced valid UTF-8 for a row expected to be invalid"
    );
}

/// Build the buffer for a content row and verify it once, before timing.
fn buffer_for(content: &str, size: usize) -> Vec<u8> {
    let (buf, valid) = match content {
        "ascii" => (gen_ascii(size), true),
        "cjk" => (gen_cjk(size), true),
        "emoji" => (gen_emoji(size), true),
        "mixed" => (gen_mixed(size), true),
        "invalid" => (gen_invalid_at(size, 0.5), false),
        // A typo'd content name used to fall into the `invalid` arm and
        // silently benchmark the wrong thing — the exact failure mode the
        // `assert_valid` / `assert_invalid` guards exist to prevent, but they
        // can only fire once the right generator has run.
        other => panic!(
            "unknown content kind {other:?}: add it to `buffer_for` and to the \
             `contents` list, or fix the typo"
        ),
    };
    // Verified exactly once, outside every timed closure.
    if valid {
        assert_valid(&buf);
    } else {
        assert_invalid(&buf);
    }
    buf
}

fn bench_from_utf8(c: &mut Criterion) {
    let sizes: &[(&str, usize)] = &[
        ("16B", 16),
        ("256B", 256),
        ("4KB", 4 * 1024),
        ("1MB", 1024 * 1024),
    ];
    let contents: &[&str] = &["ascii", "cjk", "emoji", "mixed", "invalid"];

    let mut group = c.benchmark_group("from_utf8");
    for &(size_name, size) in sizes {
        for &content in contents {
            let buf = buffer_for(content, size);

            // Report throughput from the actual buffer length, not the
            // nominal `size` (which may be larger than `buf.len()` for
            // CJK/emoji/mixed after floor-to-char-boundary).
            group.throughput(Throughput::Bytes(buf.len() as u64));

            // `iter_batched` excludes the setup cost (clone) from the
            // timed region, so only the validator is measured. The
            // expected verdict was already checked once in `buffer_for`;
            // inside the closure it is a `debug_assert!` (compiled out in
            // the bench profile) so the timed region has no extra branch.
            //
            // CAVEAT: rows shorter than `MIN_SIMD_LEN` (64 B) are routed to
            // std by `from_utf8`, so their `simd_*` arms measure the *std*
            // validator, not the SIMD kernel — compare `simd_only_*`, which
            // has no threshold. The 16 B row is exactly that case (and for
            // `invalid`, `gen_invalid_at` floors the CJK unit to 12 B, also
            // below the threshold). Keeping the arm makes the threshold
            // visible; reading it as "SIMD == std at 16 B" would be wrong.
            //
            // Batch size matters most where the measurement is most
            // sensitive: on short rows the clamp/copy machinery behind
            // `LargeInput` is a real fraction of the routine, so keep it
            // small there and only use `LargeInput` where the clone cost
            // genuinely dominates.
            let batch = if buf.len() <= 256 {
                BatchSize::SmallInput
            } else {
                BatchSize::LargeInput
            };

            group.bench_function(format!("simd_{content}_{size_name}"), |b| {
                b.iter_batched(
                    || buf.clone(),
                    |v| {
                        let r = from_utf8(black_box(v));
                        debug_assert!(r.is_ok() || content == "invalid");
                        black_box(r.ok())
                    },
                    batch,
                )
            });

            group.bench_function(format!("std_{content}_{size_name}"), |b| {
                b.iter_batched(
                    || buf.clone(),
                    |v| {
                        let r = from_utf8_std(black_box(v));
                        debug_assert!(r.is_ok() || content == "invalid");
                        black_box(r.ok())
                    },
                    batch,
                )
            });

            // The dispatcher's own decision, measurable where it *is* the whole
            // story: `threshold0_*` forces the SIMD path at every length, so
            // the difference against `simd_*` (which routes anything under
            // `MIN_SIMD_LEN` to std) isolates the dispatch cost on the 16 B
            // row, and the difference against `simd_only_*` isolates the
            // error-construction asymmetry.
            group.bench_function(format!("threshold0_{content}_{size_name}"), |b| {
                b.iter_batched(
                    || buf.clone(),
                    |v| {
                        let r = from_utf8_with_threshold(black_box(v), 0);
                        debug_assert!(r.is_ok() || content == "invalid");
                        black_box(r.ok())
                    },
                    batch,
                )
            });

            // Also measure the single-pass SIMD-only path so the
            // failure-cost asymmetry (SIMD pass + std pass in `from_utf8`
            // vs SIMD pass only in `from_utf8_simd`) is visible.
            group.bench_function(format!("simd_only_{content}_{size_name}"), |b| {
                b.iter_batched(
                    || buf.clone(),
                    |v| {
                        let r = from_utf8_simd(black_box(v));
                        debug_assert!(r.is_ok() || content == "invalid");
                        black_box(r.ok())
                    },
                    batch,
                )
            });

            // Borrowed path: no clone, no `iter_batched` at all — this is the
            // arm that matches how callers actually use a socket buffer or
            // mmap window. Skipped on the 16 B row, where it measures only
            // dispatch overhead.
            if buf.len() >= 256 {
                group.bench_function(format!("slice_{content}_{size_name}"), |b| {
                    b.iter(|| black_box(from_utf8_slice(black_box(&buf)).ok()))
                });
            }
        }
    }
    group.finish();
}

/// How does the cost of `from_utf8`'s std fallback depend on *where* the
/// first invalid byte is?
///
/// On valid data `from_utf8` is one SIMD pass. On invalid data it is one
/// SIMD pass plus one std pass, and a fail-early validator makes an early
/// error nearly free — so a single 50% row hides the worst case.
fn bench_error_position(c: &mut Criterion) {
    const SIZE: usize = 1024 * 1024;
    let mut group = c.benchmark_group("error_position");
    group.throughput(Throughput::Bytes(SIZE as u64));

    for &(name, ratio) in &[
        ("p01", 0.01_f64),
        ("p50", 0.50),
        ("p99", 0.99),
        ("last", 1.0),
    ] {
        let buf = gen_invalid_at(SIZE, ratio);
        assert_invalid(&buf);

        group.bench_function(format!("simd_{name}"), |b| {
            b.iter_batched(
                || buf.clone(),
                |v| black_box(from_utf8(black_box(v)).is_err()),
                BatchSize::LargeInput,
            )
        });
        group.bench_function(format!("simd_only_{name}"), |b| {
            b.iter_batched(
                || buf.clone(),
                |v| black_box(from_utf8_simd(black_box(v)).is_err()),
                BatchSize::LargeInput,
            )
        });
        group.bench_function(format!("std_{name}"), |b| {
            b.iter_batched(
                || buf.clone(),
                |v| black_box(from_utf8_std(black_box(v)).is_err()),
                BatchSize::LargeInput,
            )
        });

        // The borrowed single-pass arm: this is the API the docs recommend for
        // invalid-heavy workloads, and until now its rejection cost was
        // unmeasured — the two-pass story was only shown for the owned path.
        group.bench_function(format!("slice_sp_{name}"), |b| {
            b.iter(|| black_box(from_utf8_slice_simd_single_pass(black_box(&buf)).is_err()))
        });
    }
    group.finish();
}

/// Short inputs around the dispatch threshold.
///
/// `MIN_SIMD_LEN` (64 bytes) is an empirical constant; this group is what
/// justifies or corrects it. It also shows the fixed overhead the SIMD
/// prologue adds below the crossover.
fn bench_short_inputs(c: &mut Criterion) {
    let sizes: &[usize] = &[4, 8, 16, 32, 48, 64, 128];
    let mut group = c.benchmark_group("short_inputs");

    for &size in sizes {
        for content in ["ascii", "cjk"] {
            // Exact-length buffers: this group exists to justify
            // `MIN_SIMD_LEN`, so a row must measure exactly what its label
            // says. (The floored generators are only safe where the reported
            // throughput comes from the real buffer length.)
            let buf = match content {
                "ascii" => gen_ascii(size),
                _ => gen_cjk_exact(size),
            };
            assert_eq!(
                buf.len(),
                size,
                "short-input row `{content}_{size}B` must be exactly {size} bytes"
            );
            assert_valid(&buf);

            group.throughput(Throughput::Bytes(buf.len() as u64));
            let name = format!("{content}_{size}B");

            group.bench_function(format!("simd_{name}"), |b| {
                b.iter_batched(
                    || buf.clone(),
                    |v| black_box(from_utf8(black_box(v)).ok()),
                    BatchSize::SmallInput,
                )
            });
            group.bench_function(format!("std_{name}"), |b| {
                b.iter_batched(
                    || buf.clone(),
                    |v| black_box(from_utf8_std(black_box(v)).ok()),
                    BatchSize::SmallInput,
                )
            });
        }
    }
    group.finish();
}

fn main() {
    // sample_size(100) is the criterion default; use it for published numbers.
    let mut c = Criterion::default().sample_size(100);
    bench_from_utf8(&mut c);
    bench_error_position(&mut c);
    bench_short_inputs(&mut c);
}
