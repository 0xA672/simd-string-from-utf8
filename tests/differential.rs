//! Differential tests: for every input, `from_utf8` must agree with
//! `String::from_utf8` on the outcome, the returned bytes, and the
//! error fields.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use simd_string_from_utf8::{
    from_utf8, from_utf8_simd, from_utf8_slice, from_utf8_slice_simd,
    from_utf8_slice_simd_single_pass, from_utf8_slice_with_threshold, from_utf8_std,
    from_utf8_with_threshold, MIN_SIMD_LEN,
};
use std::string::String;

/// Compare one borrowed-path result against std's `str::from_utf8`.
///
/// Checks content, error fields, **and** pointer identity: a slice API that
/// copied would defeat its own purpose, and identity is exactly the property
/// that lets these paths skip `unsafe`.
fn assert_slice_result(got: Result<&str, std::str::Utf8Error>, bytes: &[u8], label: &str) {
    match (got, std::str::from_utf8(bytes)) {
        (Ok(g), Ok(e)) => {
            assert_eq!(g, e, "{label}: borrowed content differs from std");
            if !bytes.is_empty() {
                assert_eq!(
                    g.as_ptr(),
                    bytes.as_ptr(),
                    "{label}: borrowed success was not zero-copy"
                );
            }
        }
        (Err(g), Err(e)) => {
            assert_eq!(
                g.valid_up_to(),
                e.valid_up_to(),
                "{label}: borrowed valid_up_to differs"
            );
            assert_eq!(
                g.error_len(),
                e.error_len(),
                "{label}: borrowed error_len differs"
            );
        }
        (g, e) => panic!("{label}: borrowed/std outcome mismatch: got={g:?} std={e:?}"),
    }
}

/// Every borrowed entry point must agree with std on this input.
fn assert_slice_agrees_with_std(bytes: &[u8], label: &str) {
    assert_slice_result(from_utf8_slice(bytes), bytes, label);
    assert_slice_result(from_utf8_slice_simd(bytes), bytes, label);
    for t in [0usize, 1, 16, 64, 256, usize::MAX] {
        assert_slice_result(
            from_utf8_slice_with_threshold(bytes, t),
            bytes,
            &format!("{label} (slice threshold {t})"),
        );
    }

    // The single-pass variant returns its own position type instead of std's
    // `Utf8Error`, so compare its fields directly (and its zero-copy
    // identity) against std.
    match (
        from_utf8_slice_simd_single_pass(bytes),
        std::str::from_utf8(bytes),
    ) {
        (Ok(g), Ok(e)) => {
            assert_eq!(g, e, "{label}: single-pass content differs from std");
            if !bytes.is_empty() {
                assert_eq!(
                    g.as_ptr(),
                    bytes.as_ptr(),
                    "{label}: single-pass success was not zero-copy"
                );
            }
        }
        (Err(g), Err(e)) => {
            assert_eq!(
                g.valid_up_to(),
                e.valid_up_to(),
                "{label}: single-pass valid_up_to differs"
            );
            assert_eq!(
                g.error_len(),
                e.error_len(),
                "{label}: single-pass error_len differs"
            );
        }
        (g, e) => panic!("{label}: single-pass/std outcome mismatch: got={g:?} std={e:?}"),
    }
}

/// Compare our result against std's result, including error fields,
/// zero-copy identity, and the borrowed API surface.
fn assert_agrees_with_std(bytes: &[u8], label: &str) {
    let input = bytes.to_vec();
    let (ptr, len) = (input.as_ptr(), input.len());
    let ours = from_utf8(input);
    let std_res = String::from_utf8(bytes.to_vec());
    match (ours, std_res) {
        (Ok(s), Ok(s2)) => {
            assert_eq!(s, s2, "{label}: Ok strings differ");
            assert_eq!(s.len(), len, "{label}: success changed the length");
            if len > 0 {
                // The whole point of `from_utf8_unchecked` is that the Vec is
                // reused, so the returned String must own the same allocation.
                assert_eq!(s.as_ptr(), ptr, "{label}: success was not zero-copy");
            }
        }
        (Err(e), Err(e2)) => {
            assert_eq!(e.into_bytes(), e2.into_bytes(), "{label}: Err bytes differ");
        }
        (o, s) => panic!("{label}: outcome mismatch: ours={o:?} std={s:?}"),
    }

    // The borrowed entry points are the other half of the public API (and the
    // half with no `unsafe`), so every differential case covers them too.
    assert_slice_agrees_with_std(bytes, label);
}

#[test]
fn empty() {
    assert_agrees_with_std(b"", "empty");
}

#[test]
fn pure_ascii_small() {
    assert_agrees_with_std(b"hello world", "ascii-small");
}

#[test]
fn pure_ascii_large() {
    let buf: Vec<u8> = "hello world, ".repeat(10_000).into_bytes();
    assert_agrees_with_std(&buf, "ascii-large");
}

#[test]
fn cjk_dense() {
    let buf: Vec<u8> = "你好世界".repeat(5000).into_bytes();
    assert_agrees_with_std(&buf, "cjk");
}

#[test]
fn emoji_dense() {
    let buf: Vec<u8> = "😀🚀💯🦀🐙".repeat(3000).into_bytes();
    assert_agrees_with_std(&buf, "emoji");
}

#[test]
fn mixed() {
    let buf: Vec<u8> = "a 你好 b 😀 c 日本語 d ñ e".repeat(2000).into_bytes();
    assert_agrees_with_std(&buf, "mixed");
}

// Targeted bad cases: truncated multi-byte, overlong encodings,
// surrogate halves, and out-of-range 4-byte sequences.

#[test]
fn truncated_two_byte() {
    assert_agrees_with_std(&[0xC3], "trunc-2");
}

#[test]
fn truncated_three_byte() {
    assert_agrees_with_std(&[0xE4, 0xB8], "trunc-3");
}

#[test]
fn truncated_four_byte() {
    assert_agrees_with_std(&[0xF0, 0x9F, 0x98], "trunc-4");
}

#[test]
fn surrogate_pair_bytes() {
    // ED A0 80 encodes U+D800, a surrogate.
    assert_agrees_with_std(&[0xED, 0xA0, 0x80], "surrogate");
}

#[test]
fn overlong_two_byte() {
    // C0 80 is an overlong encoding of NUL.
    assert_agrees_with_std(&[0xC0, 0x80], "overlong-2");
}

#[test]
fn overlong_three_byte() {
    assert_agrees_with_std(&[0xE0, 0x80, 0xAF], "overlong-3");
}

#[test]
fn beyond_4_byte_upper_bound() {
    // F5 80 80 80 is an overlong 4-byte encoding.
    assert_agrees_with_std(&[0xF5, 0x80, 0x80, 0x80], "overlong-4");
}

#[test]
fn lone_high_byte() {
    assert_agrees_with_std(&[0x80], "lone-continuation");
}

#[test]
fn invalid_middle_of_long_buffer() {
    let mut buf: Vec<u8> = "good data ".repeat(1000).into_bytes();
    buf.push(0xED); // truncated surrogate-ish byte
    buf.extend_from_slice(b"more data");
    assert_agrees_with_std(&buf, "invalid-middle");
}

// Threshold behavior: short inputs must take the std path.

#[test]
fn short_input_uses_std_path() {
    // 4 bytes is well below MIN_SIMD_LEN (64); this exercises the
    // std branch, which is also where the std error type is produced.
    let short: Vec<u8> = b"tiny".to_vec();
    let res = from_utf8(short);
    assert_eq!(res.as_ref().map(String::as_str), Ok("tiny"));
}

/// The SIMD-only API must return the custom error type and recover the
/// bytes.
#[test]
fn simd_only_error_type() {
    let res = from_utf8_simd(vec![0xC0, 0x80]);
    assert!(res.is_err());
    let err = res.err().unwrap();
    assert_eq!(err.into_bytes(), [0xC0, 0x80]);
}

#[test]
fn min_simd_len_is_sane() {
    #[allow(clippy::assertions_on_constants)]
    {
        assert!(MIN_SIMD_LEN > 0 && MIN_SIMD_LEN < 1024);
    }
}

// ---------------------------------------------------------------------------
// T1: simd_only_error_type — InvalidUtf8 carries the full byte sequence
// ---------------------------------------------------------------------------

#[test]
fn simd_only_error_type_carries_bytes() {
    let bad: Vec<u8> = vec![0xED, 0xA0, 0x80]; // surrogate-range lead
    let res = from_utf8_simd(bad.clone());
    let err = res.expect_err("expected InvalidUtf8 for surrogate-range bytes");
    // Check Display *before* moving `err` (into_bytes takes self by value).
    let display = format!("{err}");
    assert!(
        display.contains(&bad.len().to_string()),
        "Display should contain the byte count, got: {display}"
    );
    let err_bytes = err.into_bytes();
    assert_eq!(err_bytes, bad);
}

#[test]
fn simd_only_error_type_on_truncated_multibyte() {
    // Truncated 3-byte sequence: E4 B8 (missing 80)
    let bad: Vec<u8> = vec![0xE4, 0xB8];
    let err = from_utf8_simd(bad.clone()).expect_err("truncated multibyte must fail");
    assert_eq!(err.into_bytes(), bad);
}

// ---------------------------------------------------------------------------
// T2: threshold_override_forces_simd_for_small_input
//      Verify that from_utf8_with_threshold(bytes, 0) routes to SIMD
//      for a small input that would normally use std.
//
//      KNOWN GAP, stated plainly so nobody mistakes this for a routing pin:
//      the public API exposes no way to observe *which* validator ran, and on
//      input where both agree (valid ASCII) the two paths are
//      indistinguishable. So this test asserts result equivalence, not
//      routing: it would still pass if the dispatcher inverted its length
//      comparison, dropped the `!` on `force_std_enabled()`, or never reached
//      the SIMD branch. Pinning routing needs a counter compiled into the SIMD
//      branch (a `test-hooks` feature), which is more public surface than this
//      crate wants for one assertion; the reject-direction test below is the
//      closest we get, since it at least exercises the SIMD reject path, and
//      `boundary_codepoints_valid` exercises SIMD acceptance.
// ---------------------------------------------------------------------------

#[test]
fn threshold_zero_uses_simd_for_small_valid_input() {
    // 8 bytes is well below MIN_SIMD_LEN; threshold=0 forces SIMD.
    let small = vec![0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48];
    let via_threshold =
        from_utf8_with_threshold(small.clone(), 0).expect("ASCII input must be valid");
    let via_simd = from_utf8_simd(small.clone()).expect("ASCII input must be valid via SIMD path");
    assert_eq!(
        via_threshold, via_simd,
        "threshold=0 must produce the same result as from_utf8_simd"
    );
}

#[test]
fn threshold_zero_rejects_small_invalid_input() {
    // 8 bytes containing an overlong encoding; threshold=0 forces SIMD.
    let bad: Vec<u8> = vec![0xC0, 0x80, 0x41, 0x42]; // C0 80 = overlong NUL
    let res = from_utf8_with_threshold(bad.clone(), 0);
    assert!(
        res.is_err(),
        "overlong encoding must be rejected even with threshold=0"
    );
    // Also verify the SIMD-only path rejects it
    let res_simd = from_utf8_simd(bad);
    assert!(
        res_simd.is_err(),
        "from_utf8_simd must reject overlong encoding"
    );
}

// ---------------------------------------------------------------------------
// T3: boundary_codepoints — targeted table of valid/invalid boundary cases
// ---------------------------------------------------------------------------

#[test]
fn boundary_codepoints_valid() {
    // (label, bytes) pairs. The bytes are asserted to decode back to
    // themselves via `from_utf8` (locking the zero-copy guarantee) AND
    // to pass through the SIMD path via threshold=0 (so each boundary
    // codepoint is actually exercised by the SIMD kernel, not just std).
    let cases: &[(&str, &[u8])] = &[
        ("empty", b""),
        ("ascii", b"hello"),
        ("U+00E9", &[0xC3, 0xA9]),
        ("U+00FF", &[0xC3, 0xBF]),
        ("U+07FF", &[0xDF, 0xBF]),
        ("U+0800", &[0xE0, 0xA0, 0x80]), // lowest 3-byte codepoint
        ("U+1000", &[0xE1, 0x80, 0x80]),
        ("U+4E00", &[0xE4, 0xB8, 0x80]),
        ("U+4F60", &[0xE4, 0xBD, 0xA0]),
        ("U+20AC", &[0xE2, 0x82, 0xAC]),
        ("U+2020", &[0xE2, 0x80, 0xA0]),
        ("U+FFFF", &[0xEF, 0xBF, 0xBF]),
        ("U+10000", &[0xF0, 0x90, 0x80, 0x80]),
        ("U+1F600", &[0xF0, 0x9F, 0x98, 0x80]),
        ("U+10FFFF", &[0xF4, 0x8F, 0xBF, 0xBF]),
        ("U+D7FF", &[0xED, 0x9F, 0xBF]),
        ("U+E000", &[0xEE, 0x80, 0x80]),
    ];
    for (label, bytes) in cases {
        // Self-check the golden vector: the label must match what the bytes
        // actually decode to. A mislabeled table is worse than no table — it
        // silently stops testing the boundary it claims to test.
        if let Some(hex) = label.strip_prefix("U+") {
            let expected = u32::from_str_radix(hex, 16)
                .unwrap_or_else(|_| panic!("malformed codepoint label: {label}"));
            let actual = std::str::from_utf8(bytes)
                .unwrap_or_else(|_| panic!("golden vector for {label} is not valid UTF-8"))
                .chars()
                .next()
                .expect("non-empty by construction");
            assert_eq!(
                actual as u32, expected,
                "golden vector mislabeled: {label} = {bytes:x?} decodes to U+{:04X}",
                actual as u32
            );
        }
        let res = from_utf8(bytes.to_vec());
        assert!(
            res.is_ok(),
            "valid codepoint table entry must pass: {label} = {bytes:x?}"
        );
        // Lock the zero-copy guarantee: the String's bytes are the input bytes.
        let s = res.unwrap();
        assert_eq!(
            s.as_bytes(),
            *bytes,
            "zero-copy guarantee violated: {label}"
        );
        // Also exercise the SIMD path (threshold=0 forces SIMD even
        // for short inputs).
        let simd_res = from_utf8_with_threshold(bytes.to_vec(), 0);
        assert!(
            simd_res.is_ok(),
            "SIMD path must also accept valid boundary: {label} = {bytes:x?}"
        );
        assert_eq!(
            simd_res.unwrap().as_bytes(),
            *bytes,
            "SIMD path zero-copy violated: {label}"
        );
        // The borrowed entry points are the third of the API surface, and the
        // safety-critical vectors in this table used to reach only the owned
        // ones. `assert_slice_agrees_with_std` sweeps all three borrowed
        // entry points across six thresholds and asserts pointer identity.
        assert_slice_agrees_with_std(bytes, label);
    }
}

#[test]
fn boundary_codepoints_invalid() {
    let cases: &[(&str, &[u8])] = &[
        ("U+D800 surrogate", &[0xED, 0xA0, 0x80]),
        ("U+DFFF surrogate-end", &[0xED, 0xBF, 0xBF]),
        ("above U+10FFFF", &[0xF5, 0x80, 0x80, 0x80]),
        ("truncated F5", &[0xF5, 0x80, 0x80]),
        ("U+110000", &[0xF4, 0x90, 0x80, 0x80]),
        ("overlong NUL", &[0xC0, 0x80]),
        ("overlong U+007F 2B", &[0xC0, 0xBF]),
        ("overlong U+007F 3B", &[0xE0, 0x80, 0x7F]),
        ("truncated 2B", &[0x41, 0xC3]),
        ("truncated 3B", &[0x41, 0xE4, 0xB8]),
        ("truncated 4B", &[0x41, 0xF0, 0x9F, 0x98]),
        ("lone continuation", &[0x80]),
        ("ASCII + lone cont", &[0x41, 0x80]),
        ("invalid lead F7", &[0xF7]),
        ("5-byte seq F8", &[0xF8, 0x88, 0x80, 0x80, 0x80]),
    ];
    for (label, bytes) in cases {
        let res = from_utf8(bytes.to_vec());
        assert!(
            res.is_err(),
            "invalid codepoint table entry must fail: {label} = {bytes:x?}"
        );
        // Err case: the returned FromUtf8Error must carry the original bytes back
        if let Err(e) = res {
            assert_eq!(
                e.into_bytes(),
                bytes.to_vec(),
                "error must return original bytes: {label}"
            );
        }
        // Also exercise the SIMD path.
        let simd_res = from_utf8_with_threshold(bytes.to_vec(), 0);
        assert!(
            simd_res.is_err(),
            "SIMD path must also reject: {label} = {bytes:x?}"
        );
    }
}

// ---------------------------------------------------------------------------
// F6: error-field comparison — InvalidUtf8::valid_up_to() / error_len()
// must match the values that std::string::FromUtf8Error reports.
// ---------------------------------------------------------------------------

/// For a given invalid byte sequence, compare `InvalidUtf8::valid_up_to()`
/// and `error_len()` against the values that `str::Utf8Error` reports.
/// Works under both default and `force-std` features: the `force-std`
/// path now extracts real fields from `FromUtf8Error::utf8_error()`.
fn assert_error_fields_match_std(bytes: &[u8], label: &str) {
    // Use `str::from_utf8` to get a `str::Utf8Error` which has the
    // same `valid_up_to` / `error_len` fields as the SIMD compat tier.
    let std_utf8_err = match std::str::from_utf8(bytes) {
        Ok(_) => panic!("{label}: std must reject {bytes:x?}"),
        Err(e) => e,
    };

    let simd_err = from_utf8_simd(bytes.to_vec())
        .err()
        .unwrap_or_else(|| panic!("{label}: SIMD must reject {bytes:x?}"));

    let std_vu = std_utf8_err.valid_up_to();
    let std_el = std_utf8_err.error_len();
    let simd_vu = simd_err.valid_up_to();
    let simd_el = simd_err.error_len();

    assert_eq!(
        simd_vu, std_vu,
        "{label}: valid_up_to mismatch: simd={simd_vu} std={std_vu}"
    );
    assert_eq!(
        simd_el, std_el,
        "{label}: error_len mismatch: simd={simd_el:?} std={std_el:?}"
    );
}

// Error-field constants verified empirically against rustc 1.81 (nightly
// f3865b2a4, 2026-09-29) and simdutf8 0.1.5 compat tier, 2026-11-22.
// All hardcoded values below match `str::Utf8Error::valid_up_to()` /
// `error_len()` as reported by the cross-check helper above.

#[test]
fn error_fields_overlong_two_byte() {
    // C0 80: overlong NUL. valid_up_to = 0, error_len = Some(1).
    // Verified: std::str::Utf8Error reports (0, Some(1)) for all
    // overlong encodings (the lead byte is identified as the 1-byte
    // error start, not the full sequence).
    let bytes: &[u8] = &[0xC0, 0x80];
    let err = from_utf8_simd(bytes.to_vec()).expect_err("must fail");
    assert_eq!(err.valid_up_to(), 0, "C0 80: valid_up_to must be 0");
    assert_eq!(
        err.error_len(),
        Some(1),
        "C0 80: error_len must be Some(1) (lead byte identified as error start)"
    );
    assert_error_fields_match_std(bytes, "C0-80");
}

#[test]
fn error_fields_truncated_four_byte() {
    // F0 9F 98: truncated 4-byte (missing last byte). valid_up_to = 0.
    // error_len = None because the sequence is incomplete.
    let bytes: &[u8] = &[0xF0, 0x9F, 0x98];
    let err = from_utf8_simd(bytes.to_vec()).expect_err("must fail");
    assert_eq!(err.valid_up_to(), 0, "F0 9F 98: valid_up_to must be 0");
    assert_eq!(
        err.error_len(),
        None,
        "F0 9F 98: truncated seq has no complete error_len"
    );
    assert_error_fields_match_std(bytes, "F0-9F-98-truncated");
}

#[test]
fn error_fields_lone_continuation_after_ascii() {
    // "A\x80": valid ASCII up to index 1, then lone continuation at index 1.
    // Verified: std reports (1, Some(1)).
    let bytes: &[u8] = b"A\x80";
    let err = from_utf8_simd(bytes.to_vec()).expect_err("must fail");
    assert_eq!(
        err.valid_up_to(),
        1,
        "lone continuation after ASCII: valid_up_to must be 1"
    );
    assert_eq!(
        err.error_len(),
        Some(1),
        "lone continuation after ASCII: error_len must be Some(1)"
    );
    assert_error_fields_match_std(bytes, "lone-continuation");
}

#[test]
fn error_fields_surrogate_in_buffer() {
    // "ok ED A0 80 bad": surrogate in the middle of a buffer.
    // Verified: std reports (2, Some(1)) — valid_up_to points at the
    // start of the invalid sequence; error_len is Some(1) because
    // std identifies the first byte of the error.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"ok");
    bytes.extend_from_slice(&[0xED, 0xA0, 0x80]);
    bytes.extend_from_slice(b"bad");
    let err = from_utf8_simd(bytes.clone()).expect_err("must fail");
    assert_eq!(
        err.valid_up_to(),
        2,
        "surrogate in buffer: valid_up_to must be 2 (start of ED A0 80)"
    );
    assert_error_fields_match_std(&bytes, "surrogate-in-buffer");
}

// ---------------------------------------------------------------------------
// N11: property test — splice valid UTF-8 units with random mutations
// and verify full field parity against std. Uses `rand` (the only
// consumer of the dev-dependency).
// ---------------------------------------------------------------------------

#[test]
fn property_spliced_utf8() {
    // Seeded, and the seed is *injectable*: a failure prints the command to
    // replay it (`SIMD_UTF8_SEED=<n> cargo test ...`), so CI repros do not
    // require editing the test source.
    let seed: u64 = std::env::var("SIMD_UTF8_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(rand::random);
    println!("property_spliced_utf8: seed = {seed} (replay with SIMD_UTF8_SEED={seed})");
    let mut rng = StdRng::seed_from_u64(seed);
    // A pool of valid multi-byte units to splice.
    let units: &[&[u8]] = &[
        b"hello",
        "你".as_bytes(),
        "😀".as_bytes(),
        "€".as_bytes(),
        "ü".as_bytes(),
        "🚀".as_bytes(),
    ];
    // Miri interprets every instruction, so 10k iterations would blow the
    // CI budget. Keep the full sweep on real hardware.
    let iters = if cfg!(miri) { 200 } else { 10_000 };
    for _i in 0..iters {
        let mut buf: Vec<u8> = Vec::new();
        // Build a random splicing of valid units.
        let n_units: usize = rng.gen_range(0..32);
        for _ in 0..n_units {
            let u = units[rng.gen_range(0..units.len())];
            buf.extend_from_slice(u);
        }
        // Randomly truncate (produces incomplete trailing sequences).
        if !buf.is_empty() && rng.gen_bool(0.3) {
            let cut = rng.gen_range(0..buf.len() + 1);
            buf.truncate(cut);
        }
        // Inject up to two random bytes. A single mutation often produces
        // just one bad byte; two also produce adjacent invalid sequences and
        // shifted continuation runs, which is where per-chunk kernels most
        // often diverge from std.
        if !buf.is_empty() {
            for _ in 0..rng.gen_range(0..=2) {
                let pos = rng.gen_range(0..=buf.len().saturating_sub(1));
                buf.insert(pos, rng.gen());
            }
        }
        // Delete 1-2 bytes: produces a truncated multi-byte sequence at an
        // *interior* position, an error shape insertion rarely generates.
        if !buf.is_empty() && rng.gen_bool(0.15) {
            for _ in 0..rng.gen_range(1..=2) {
                if buf.is_empty() {
                    break;
                }
                let pos = rng.gen_range(0..buf.len());
                buf.remove(pos);
            }
        }
        // Swap two adjacent bytes: can turn one valid multi-byte character
        // into a *different valid* one, so this tests content parity rather
        // than verdict parity — the case a verdict-only check would miss.
        if buf.len() >= 2 && rng.gen_bool(0.10) {
            let pos = rng.gen_range(0..buf.len() - 1);
            buf.swap(pos, pos + 1);
        }
        // Occasionally land exactly on the dispatch threshold: `bytes.len() >=
        // MIN_SIMD_LEN` is the crate's only routing decision, so the property
        // test must exercise both sides of it rather than whichever side the
        // generator happened to produce.
        if rng.gen_bool(0.1) && buf.len() < MIN_SIMD_LEN {
            buf.resize(MIN_SIMD_LEN, b'a');
        }
        // Full parity check: verdict + fields must match std.
        // Clone before moving buf into from_utf8.
        let orig_bytes = buf.clone();
        let std_res = String::from_utf8(orig_bytes.clone());
        let ours_res = from_utf8(buf);
        match (ours_res, std_res) {
            (Ok(s), Ok(s2)) => assert_eq!(s, s2, "property: Ok mismatch"),
            (Err(e), Err(e2)) => {
                assert_eq!(
                    e.into_bytes(),
                    e2.into_bytes(),
                    "property: Err bytes mismatch"
                );
            }
            (o, s) => panic!("property: outcome mismatch: ours={o:?} std={s:?}"),
        }
        // For invalid inputs, check field parity via from_utf8_simd.
        if std::str::from_utf8(&orig_bytes).is_err() {
            assert_error_fields_match_std(&orig_bytes, "property");
        }
    }
}

#[test]
fn boundary_table_field_parity() {
    // Divergent-risk list: every entry here must be **invalid**. The guard at
    // the bottom of the loop asserts that rather than skipping, so a case
    // that is accidentally valid (or a stale label) fails loudly instead of
    // silently shrinking coverage.
    //
    // Note `F0 8F BF BF` is an *overlong* 4-byte form (an `F0` lead requires
    // a second byte in 0x90..=0xBF), so it is invalid and belongs here.
    // U+10FFFF itself is `F4 8F BF BF`, which lives in the *valid* table.
    let invalid_cases: &[&[u8]] = &[
        &[0xC0, 0x80],                   // overlong NUL
        &[0xC0, 0xBF],                   // overlong U+007F 2B
        &[0xE0, 0x80, 0xAF],             // overlong 3B of U+00AF
        &[0xE0, 0x80, 0x7F],             // overlong 3B of U+007F
        &[0xE0, 0x9F, 0xBF],             // max overlong 3B
        &[0xED, 0xA0, 0x80],             // U+D800 surrogate
        &[0xED, 0xBF, 0xBF],             // U+DFFF surrogate-end
        &[0xF0, 0x8F, 0xBF, 0xBF],       // overlong 4B (invalid; MUST stay)
        &[0xF4, 0x90, 0x80, 0x80],       // U+110000
        &[0xF5, 0x80, 0x80, 0x80],       // above range
        &[0xF5, 0x80, 0x80],             // truncated F5
        &[0xF0, 0x9F, 0x98],             // truncated 4B
        &[0xE4, 0xB8],                   // truncated 3B
        &[0xC3],                         // truncated 2B
        &[0x80],                         // lone cont at pos 0
        &[0x41, 0x80],                   // lone cont after ASCII
        &[0x41, 0x42, 0x80, 0x43],       // lone cont mid
        &[0x41, 0x42, 0x43, 0x80],       // lone cont at last
        &[0xF7],                         // invalid lead
        &[0xF8, 0x88, 0x80, 0x80, 0x80], // 5-byte seq
    ];
    for &bytes in invalid_cases {
        // Enforce the table's contract instead of skipping: a valid entry in
        // the invalid table is a coverage bug, not something to tolerate.
        assert!(
            std::str::from_utf8(bytes).is_err(),
            "invalid table contains a VALID sequence: {bytes:x?} — move it to \
             boundary_codepoints_valid"
        );
        assert_error_fields_match_std(bytes, &format!("{bytes:x?}"));
    }
}

// ---------------------------------------------------------------------------
// Dispatcher-boundary coverage. `from_utf8` switches on
// `bytes.len() >= MIN_SIMD_LEN`; these tests pin the exact boundary and
// the documented "force std" idiom.
// ---------------------------------------------------------------------------

#[test]
fn threshold_boundary_length_sweep() {
    // 60..=70 straddles MIN_SIMD_LEN (64): the dispatcher's exact
    // boundary. 128/256 pin the mid-size regime. Valid and invalid
    // buffers of the same length are both exercised so that the
    // accept and reject paths are checked at the switchover.
    //
    // The power-of-two +/- 1 lengths sit on SIMD *chunk* boundaries rather
    // than dispatch boundaries: AVX2 processes 32 bytes per iteration, so
    // 1024/4096/65536 end exactly on a chunk edge (tail-handling epilogue
    // never runs) while +1 forces a 1-byte tail through it. Without these the
    // deterministic suite only ever saw inputs of 1-8 chunks with a tail of
    // 0-8 bytes, and per-chunk error reporting at scale was covered by the
    // 8 KB `large_invalid_input_through_simd` case alone.
    let mut lengths: Vec<usize> = (60..=70).collect();
    lengths.extend_from_slice(&[128, 256, 1024, 1025, 4096, 4097, 65536, 65537]);
    // Miri interprets every instruction (~100-1000x slowdown) and cannot run
    // the SIMD kernels, so each >= 4 KiB length — and each length walks the
    // whole API matrix (three entry-point families x six thresholds x three
    // content kinds) more than ten times — is the single largest unaccounted
    // Miri cost in this suite. That cost scales with every length added here,
    // and the chunk-boundary coverage at scale is exactly what the scheduled
    // fuzz campaign covers (`-max_len=1048576`), so drop the large rows under
    // Miri and keep them on real hardware.
    if cfg!(miri) {
        lengths.retain(|&len| len < 4096);
    }

    for len in lengths {
        // Valid: pure ASCII of exactly `len` bytes.
        let valid: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
        assert_agrees_with_std(&valid, &format!("boundary-valid-{len}"));

        // Invalid: same buffer with a 0xFF planted at len/2. 0xFF is
        // never valid, whatever its position.
        let mut invalid = valid;
        invalid[len / 2] = 0xFF;
        assert_agrees_with_std(&invalid, &format!("boundary-invalid-{len}"));
        assert_error_fields_match_std(&invalid, &format!("boundary-invalid-{len}"));

        // Valid multi-byte at the boundary: whole 3-byte CJK chars, so
        // the SIMD kernel sees continuation-byte dense data too.
        let reps = len / 3;
        let cjk: Vec<u8> = "你"
            .as_bytes()
            .iter()
            .copied()
            .cycle()
            .take(reps * 3)
            .collect();
        assert_agrees_with_std(&cjk, &format!("boundary-cjk-{len}"));
    }
}

#[test]
fn threshold_usize_max_forces_std() {
    // Documented idiom for "never take the SIMD path". Inputs larger
    // than MIN_SIMD_LEN would otherwise route to SIMD, and an invalid
    // one exercises the fall-through branch.
    let valid: Vec<u8> = vec![b'x'; 4096];
    assert_eq!(
        from_utf8_with_threshold(valid.clone(), usize::MAX).unwrap(),
        from_utf8_std(valid).unwrap()
    );

    let mut invalid = vec![b'x'; 4096];
    invalid[2048] = 0xFF;
    let ours = from_utf8_with_threshold(invalid.clone(), usize::MAX);
    let std_res = from_utf8_std(invalid);
    assert_eq!(ours.is_err(), std_res.is_err());
    assert_eq!(
        ours.err().map(|e| e.into_bytes()),
        std_res.err().map(|e| e.into_bytes())
    );
}

#[test]
fn large_invalid_input_through_simd() {
    // The SIMD-only error path is only covered on tiny inputs elsewhere;
    // push at least one error position through a multi-chunk SIMD kernel
    // so the compat `valid_up_to`/`error_len` reporting is exercised at
    // scale (not only under fuzzing).
    let mut bytes: Vec<u8> = "你好世界"
        .as_bytes()
        .iter()
        .copied()
        .cycle()
        .take(8192)
        .collect();
    // Plant 0xFF on a character boundary (4095 is a multiple of the 3-byte
    // unit length) so `valid_up_to` is exactly the plant position.
    let pos = 4095;
    bytes[pos] = 0xFF;

    let err = from_utf8_simd(bytes.clone()).expect_err("0xFF must be rejected");
    assert_eq!(err.valid_up_to(), 4095);
    assert_eq!(err.error_len(), Some(1));
    assert_eq!(err.into_bytes(), bytes);

    assert_error_fields_match_std(&bytes, "large-invalid-simd");
    assert_agrees_with_std(&bytes, "large-invalid-simd");
}

#[test]
fn invalid_utf8_is_a_boxed_error() {
    // Guards the MSRV claim (`core::error::Error` on 1.81): the error
    // must be usable as a trait object, not just implementable.
    let err: Box<dyn std::error::Error + Send + Sync> =
        Box::new(from_utf8_simd(vec![0xFF]).unwrap_err());
    let msg = err.to_string();
    assert!(msg.contains("invalid UTF-8"), "unexpected Display: {msg}");
}

#[test]
fn invalid_utf8_as_bytes_and_as_ref() {
    let bad: Vec<u8> = vec![0xC0, 0x80, 0xFF];
    let err = from_utf8_simd(bad.clone()).expect_err("overlong + 0xFF must fail");

    // Borrowing accessor, then the AsRef path: both must expose the original
    // bytes *without* consuming the error (a refactor that took `self` by
    // value would fail to compile here, which is the point).
    assert_eq!(err.as_bytes(), &bad[..]);
    assert_eq!(AsRef::<[u8]>::as_ref(&err), &bad[..]);
    assert_eq!(err.into_bytes(), bad);
}

#[test]
fn display_reports_truncated_sequence_shape() {
    // A truncated 4-byte sequence at end-of-buffer: `error_len()` is `None`,
    // which selects the other `Display` arm than the one
    // `simd_only_error_type_carries_bytes` covers.
    let bad: Vec<u8> = vec![0xF0, 0x9F, 0x98];
    let err = from_utf8_simd(bad.clone()).expect_err("truncated sequence must fail");
    assert_eq!(
        err.error_len(),
        None,
        "truncated sequence reports no length"
    );

    let msg = format!("{err}");
    assert!(
        msg.contains("truncated"),
        "Display must name the truncation, got: {msg}"
    );
    assert!(
        msg.contains(&bad.len().to_string()),
        "Display must mention the buffer size, got: {msg}"
    );
}

#[test]
fn from_utf8_error_converts_into_invalid_utf8() {
    // The `From<FromUtf8Error>` bridge: same buffer, same position fields,
    // reachable from the owned std API without going through SIMD.
    let bad: Vec<u8> = vec![0x41, 0xED, 0xA0, 0x80];
    let std_err =
        <String as TryFrom<Vec<u8>>>::try_from(bad.clone()).expect_err("surrogate bytes must fail");
    let expected = (0usize, None::<usize>);
    let std_fields = (
        std_err.utf8_error().valid_up_to(),
        std_err.utf8_error().error_len(),
    );

    let converted: simd_string_from_utf8::InvalidUtf8 = std_err.into();
    assert_eq!(converted.as_bytes(), &bad[..]);
    assert_eq!(
        (converted.valid_up_to(), converted.error_len()),
        std_fields,
        "From<FromUtf8Error> must preserve the position fields"
    );
    assert_ne!(
        std_fields, expected,
        "test input should fail at a nonzero offset"
    );
}

// ---------------------------------------------------------------------------
// Borrowed-path coverage. `from_utf8_slice` hard-codes `MIN_SIMD_LEN`, so the
// 63/64/65 switchover has to be pinned there specifically, and
// `from_utf8_slice_with_threshold` must honour the same override idioms as
// the owned API (including `usize::MAX` = force std).
// ---------------------------------------------------------------------------

#[test]
fn slice_threshold_boundary_63_64_65() {
    for len in [60, 63, 64, 65, 66] {
        // Valid ASCII.
        let valid: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
        assert_slice_agrees_with_std(&valid, &format!("slice-valid-{len}"));

        // Invalid: 0xFF planted mid-buffer.
        let mut invalid = valid.clone();
        invalid[len / 2] = 0xFF;
        assert_slice_agrees_with_std(&invalid, &format!("slice-invalid-{len}"));

        // Valid multi-byte, so the kernel sees continuation bytes at the
        // switchover too.
        let cjk: Vec<u8> = "你"
            .as_bytes()
            .iter()
            .copied()
            .cycle()
            .take(len / 3 * 3)
            .collect();
        assert_slice_agrees_with_std(&cjk, &format!("slice-cjk-{len}"));
    }
}

#[test]
fn slice_threshold_usize_max_forces_std() {
    // The documented "force std" idiom must work on the borrowed path too,
    // which is the whole reason `from_utf8_slice_with_threshold` exists: a
    // caller whose measured crossover differs from MIN_SIMD_LEN can override
    // the owned path, and previously had no equivalent lever here.
    let valid: Vec<u8> = vec![b'x'; 4096];
    let forced = from_utf8_slice_with_threshold(&valid, usize::MAX).unwrap();
    assert_eq!(forced, std::str::from_utf8(&valid).unwrap());
    assert_eq!(
        forced.as_ptr(),
        valid.as_ptr(),
        "forcing std must still be zero-copy on the borrow path"
    );

    let mut invalid = valid.clone();
    invalid[2048] = 0xFF;
    let ours = from_utf8_slice_with_threshold(&invalid, usize::MAX).unwrap_err();
    let std_err = std::str::from_utf8(&invalid).unwrap_err();
    assert_eq!(ours.valid_up_to(), std_err.valid_up_to());
    assert_eq!(ours.error_len(), std_err.error_len());
}

#[test]
fn slice_property_spliced_utf8() {
    // Borrowed-path counterpart of `property_spliced_utf8`: same generator,
    // fewer iterations (the owned property test already covers the density).
    let seed: u64 = std::env::var("SIMD_UTF8_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(rand::random);
    println!("slice_property_spliced_utf8: seed = {seed} (replay with SIMD_UTF8_SEED={seed})");
    let mut rng = StdRng::seed_from_u64(seed);
    let units: &[&[u8]] = &[
        b"hello",
        "你".as_bytes(),
        "😀".as_bytes(),
        "€".as_bytes(),
        "ü".as_bytes(),
        "🚀".as_bytes(),
    ];
    let iters = if cfg!(miri) { 50 } else { 2_000 };
    for _ in 0..iters {
        let mut buf: Vec<u8> = Vec::new();
        for _ in 0..rng.gen_range(0..16) {
            buf.extend_from_slice(units[rng.gen_range(0..units.len())]);
        }
        if !buf.is_empty() && rng.gen_bool(0.3) {
            let cut = rng.gen_range(0..buf.len() + 1);
            buf.truncate(cut);
        }
        if !buf.is_empty() {
            for _ in 0..rng.gen_range(0..=2) {
                let pos = rng.gen_range(0..buf.len());
                buf.insert(pos, rng.gen());
            }
        }
        if !buf.is_empty() && rng.gen_bool(0.15) {
            for _ in 0..rng.gen_range(1..=2) {
                if buf.is_empty() {
                    break;
                }
                let pos = rng.gen_range(0..buf.len());
                buf.remove(pos);
            }
        }
        if buf.len() >= 2 && rng.gen_bool(0.10) {
            let pos = rng.gen_range(0..buf.len() - 1);
            buf.swap(pos, pos + 1);
        }
        if rng.gen_bool(0.1) && buf.len() < MIN_SIMD_LEN {
            buf.resize(MIN_SIMD_LEN, b'a');
        }
        assert_slice_agrees_with_std(&buf, "slice-property");
    }
}

/// Compare the owned threshold dispatcher against std for one threshold.
fn assert_owned_threshold_agrees(bytes: &[u8], threshold: usize, label: &str) {
    let got = from_utf8_with_threshold(bytes.to_vec(), threshold);
    match (got, String::from_utf8(bytes.to_vec())) {
        (Ok(s), Ok(e)) => assert_eq!(s, e, "{label}: Ok content differs from std"),
        (Err(g), Err(e)) => assert_eq!(
            g.into_bytes(),
            e.into_bytes(),
            "{label}: Err bytes differ from std"
        ),
        (g, e) => panic!("{label}: outcome mismatch: got={g:?} std={e:?}"),
    }
}

#[test]
fn owned_threshold_boundary_60_70() {
    // `slice_threshold_boundary_63_64_65` pins the borrowed seam; the owned
    // dispatcher takes an explicit threshold, so it must be swept as a
    // two-dimensional space (length x threshold) rather than only through
    // `from_utf8`'s hard-coded `MIN_SIMD_LEN`. Unit tests run under Miri,
    // MSRV and --release, where fuzzing does not.
    for len in 60..=70usize {
        for t in [0usize, 60, 63, 64, 65, 70, usize::MAX] {
            let valid: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
            assert_owned_threshold_agrees(&valid, t, &format!("owned-valid-{len}-t{t}"));

            let mut invalid = valid.clone();
            invalid[len / 2] = 0xFF;
            assert_owned_threshold_agrees(&invalid, t, &format!("owned-invalid-{len}-t{t}"));

            // Multi-byte content, so the kernel sees continuation bytes on
            // whichever side of the seam the threshold puts it.
            let cjk: Vec<u8> = "你"
                .as_bytes()
                .iter()
                .copied()
                .cycle()
                .take(len / 3 * 3)
                .collect();
            assert_owned_threshold_agrees(&cjk, t, &format!("owned-cjk-{len}-t{t}"));
        }
    }
}
