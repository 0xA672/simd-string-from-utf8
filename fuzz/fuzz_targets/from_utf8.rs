#![no_main]
//! Differential fuzz target: for every input, every public entry point must
//! agree with std (`String::from_utf8` / `str::from_utf8`) on the outcome, on
//! the content, and — where the input is invalid — on the error fields. The
//! threshold dispatcher must agree with std across a sweep of thresholds, and
//! both the owned and borrowed paths must be zero-copy.
//!
//! (`#![no_main]` is an inner attribute, and inner attributes must precede
//! the module's items and outer attributes — which is why it sits first and
//! the module docs are `//!` lines, themselves inner attributes, after it.)

use libfuzzer_sys::fuzz_target;
use simd_string_from_utf8::{
    from_utf8, from_utf8_simd, from_utf8_slice, from_utf8_slice_simd,
    from_utf8_slice_simd_single_pass, from_utf8_slice_with_threshold, from_utf8_std,
    from_utf8_with_threshold,
};

/// Check a borrowed-path result against std, including field parity and the
/// zero-copy pointer identity (a slice API that copied would defeat its own
/// purpose, and would mean the unsafe-free path disagrees about identity).
fn check_slice(got: Result<&str, std::str::Utf8Error>, bytes: &[u8], what: &str) {
    match (got, std::str::from_utf8(bytes)) {
        (Ok(g), Ok(e)) => {
            assert_eq!(g, e, "{what}: content mismatch");
            if !bytes.is_empty() {
                assert_eq!(
                    g.as_ptr(),
                    bytes.as_ptr(),
                    "{what}: success was not zero-copy"
                );
            }
        }
        (Err(g), Err(e)) => {
            assert_eq!(g.valid_up_to(), e.valid_up_to(), "{what}: valid_up_to");
            assert_eq!(g.error_len(), e.error_len(), "{what}: error_len");
        }
        (g, e) => panic!("{what}: outcome mismatch: got={g:?} std={e:?}"),
    }
}

fuzz_target!(|bytes: &[u8]| {
    let input = bytes.to_vec();
    let (ptr, len) = (input.as_ptr(), input.len());
    let ours = from_utf8(input);
    let std_res = String::from_utf8(bytes.to_vec());

    // Capture the canonical byte form *before* the parity match consumes
    // `std_res` (a moved-then-borrowed value does not compile, and the fuzz
    // crate was never actually built until now, so this was latent).
    let std_bytes: Vec<u8> = match &std_res {
        Ok(s) => s.as_bytes().to_vec(),
        Err(e) => e.as_bytes().to_vec(),
    };

    // (a) drop-in parity: from_utf8 vs String::from_utf8, plus zero-copy.
    match (ours, std_res) {
        (Ok(s), Ok(s2)) => {
            assert_eq!(s, s2, "Ok mismatch");
            assert_eq!(s.len(), len, "length changed");
            if len > 0 {
                assert_eq!(s.as_ptr(), ptr, "success was not zero-copy");
            }
        }
        (Err(e), Err(e2)) => {
            assert_eq!(e.into_bytes(), e2.into_bytes(), "Err bytes mismatch");
        }
        (o, s) => panic!("outcome mismatch: ours={o:?} std={s:?}"),
    }

    // (b) SIMD-only surface: verdict + field parity vs str::Utf8Error.
    let std_uerr = std::str::from_utf8(bytes).err();
    let simd_res = from_utf8_simd(bytes.to_vec());
    match (&simd_res, &std_uerr) {
        (Err(e), Some(ue)) => {
            assert_eq!(e.valid_up_to(), ue.valid_up_to(), "valid_up_to");
            assert_eq!(e.error_len(), ue.error_len(), "error_len");
            assert_eq!(e.as_bytes(), bytes, "error must carry the input bytes");
        }
        (Ok(_), None) => {}
        (o, s) => panic!("simd/std outcome mismatch: ours={o:?} std_err={s:?}"),
    }

    // (c) dispatcher agreement for a sweep of thresholds.
    for t in [0usize, 1, 16, 64, 256, usize::MAX] {
        let threshold_res = from_utf8_with_threshold(bytes.to_vec(), t);
        let threshold_outcome: Vec<u8> = match threshold_res {
            Ok(s) => s.into_bytes(),
            Err(e) => e.into_bytes(),
        };
        assert_eq!(threshold_outcome, std_bytes, "threshold {t} disagreement");
    }

    // (d) borrowed surface — the paths that contain no `unsafe`, so they must
    // be exercised by the fuzzer rather than merely by unit tables.
    check_slice(from_utf8_slice(bytes), bytes, "from_utf8_slice");
    check_slice(from_utf8_slice_simd(bytes), bytes, "from_utf8_slice_simd");
    for t in [0usize, 1, 16, 64, 256, usize::MAX] {
        check_slice(
            from_utf8_slice_with_threshold(bytes, t),
            bytes,
            "from_utf8_slice_with_threshold",
        );
    }

    // (e) the single-pass borrowed API: its own position type must still
    // agree with std field-for-field, and success must stay zero-copy.
    match (
        from_utf8_slice_simd_single_pass(bytes),
        std::str::from_utf8(bytes),
    ) {
        (Ok(g), Ok(e)) => {
            assert_eq!(g, e, "single-pass content mismatch");
            if !bytes.is_empty() {
                assert_eq!(g.as_ptr(), bytes.as_ptr(), "single-pass not zero-copy");
            }
        }
        (Err(g), Err(e)) => {
            assert_eq!(g.valid_up_to(), e.valid_up_to(), "single-pass valid_up_to");
            assert_eq!(g.error_len(), e.error_len(), "single-pass error_len");
        }
        (g, e) => panic!("single-pass/std outcome mismatch: got={g:?} std={e:?}"),
    }

    // (f) the explicit std entry point must be byte-identical to std itself.
    // It is a one-line wrapper, but "one-line wrapper" is exactly the kind of
    // claim that rots silently.
    match (
        from_utf8_std(bytes.to_vec()),
        String::from_utf8(bytes.to_vec()),
    ) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "from_utf8_std content mismatch"),
        (Err(a), Err(b)) => assert_eq!(
            a.into_bytes(),
            b.into_bytes(),
            "from_utf8_std Err bytes mismatch"
        ),
        (a, b) => panic!("from_utf8_std/std outcome mismatch: got={a:?} std={b:?}"),
    }

    // (g) the public `From<FromUtf8Error>` bridge is how callers funnel both
    // APIs into one error type; it must preserve the bytes and both fields.
    if let Err(e) = String::from_utf8(bytes.to_vec()) {
        let converted: simd_string_from_utf8::InvalidUtf8 = e.into();
        assert_eq!(converted.as_bytes(), bytes, "converted error lost the bytes");
        let ue = std::str::from_utf8(bytes).unwrap_err();
        assert_eq!(
            converted.valid_up_to(),
            ue.valid_up_to(),
            "converted valid_up_to"
        );
        assert_eq!(converted.error_len(), ue.error_len(), "converted error_len");
    }

    // (h) input-derived thresholds. The fixed sweep in (c) only lands on the
    // dispatcher's `len >= min_simd_len` seam by luck; these hit it exactly
    // (len-1, len, len+1) and otherwise vary with the corpus, so the routing
    // decision is exercised as a function of input length rather than at six
    // canonical values.
    let len = bytes.len();
    for t in [
        len.saturating_sub(1),
        len,
        len.saturating_add(1),
        usize::from(bytes.first().copied().unwrap_or(0)) * 64,
    ] {
        check_slice(
            from_utf8_slice_with_threshold(bytes, t),
            bytes,
            "derived threshold",
        );
        let outcome: Vec<u8> = match from_utf8_with_threshold(bytes.to_vec(), t) {
            Ok(s) => s.into_bytes(),
            Err(e) => e.into_bytes(),
        };
        assert_eq!(outcome, std_bytes, "derived threshold {t} disagreement");
    }
});
