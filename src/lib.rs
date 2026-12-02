//! SIMD-accelerated drop-in replacement for [`String::from_utf8`].
//!
//! `String::from_utf8` does two things: it validates the bytes are legal
//! UTF-8, and on success it reinterprets the buffer in place (zero copy).
//! The validation step is exactly what this crate accelerates, using the
//! [`simdutf8`] crate to check UTF-8 validity at SIMD speeds and then
//! calling the standard library to reinterpret a validated `Vec<u8>` as a
//! `String` without copying.
//!
//! ## Why not just `String::from_utf8`?
//!
//! For large buffers the standard library's validator is a byte-at-a-time
//! loop. For inputs of a few hundred bytes and up — especially content that
//! contains many multi-byte characters such as Chinese text, emoji, or heavy
//! escaping — the SIMD validator is substantially faster: measured 5-8x on
//! multi-byte-dense data, and ~1.7-2.5x on pure ASCII, on AVX2 hardware (see
//! the README table for the full matrix and its caveats). For short inputs
//! the fixed overhead of feature detection and SIMD prologue makes the
//! SIMD path slower, so by default this crate falls back to the
//! standard library for inputs shorter than [`MIN_SIMD_LEN`].
//!
//! ## Guarantees
//!
//! * For any `Vec<u8>`, `from_utf8` returns the **same** result as
//!   `String::from_utf8`: on success the `String` contains the same
//!   bytes; on failure the error carries the same `Vec<u8>` back.
//!   Use `from_utf8_simd` to get the custom `InvalidUtf8` error type
//!   which exposes `valid_up_to()` and `error_len()` publicly.
//! * The unsafe core is confined to a single call to
//!   [`String::from_utf8_unchecked`], immediately after a full
//!   validation pass over the same bytes, and it is verified against the
//!   standard library by the differential test suite and by optional
//!   fuzzing.
//!
//! ## When it is NOT faster
//!
//! - **Short inputs** below `MIN_SIMD_LEN` (64 bytes) always route to
//!   std.
//! - **Pure ASCII inputs**: the SIMD path *is* taken for ASCII inputs at
//!   or above the threshold, but on many CPUs the std validator's SWAR
//!   fast path is competitive with the SIMD kernels on single-byte data.
//!   The crate's SIMD path only reliably wins on multi-byte-dense content
//!   (CJK, emoji, mixed text). Measured on an SSE2-only build the two paths
//!   are at parity across the whole 16 B – 1 MB sweep; on AVX2 the SIMD
//!   path wins ASCII by ~1.7–2.5× above 256 B. Callers that need to
//!   guarantee std-equivalent performance on ASCII should use
//!   [`from_utf8_std`] or pass `usize::MAX` as the threshold to
//!   [`from_utf8_with_threshold`] — since no buffer can be `usize::MAX`
//!   bytes long, this deterministically forces the std path on every
//!   input.
//!
//! Run the `criterion` benchmark suite for your own workload:
//! `cargo bench --features verify-simd` (adds a cross-check pass, see
//! below) or with defaults for clean timings.
//!
//! ## Miri
//!
//! SIMD intrinsics cannot be run under Miri. Use the `force-std`
//! feature to force the pure-std path when running the test suite under
//! Miri: `cargo +nightly miri test --features force-std`.
//!
//! ## Features
//!
//! * `force-std` — disable the SIMD path entirely (Miri-friendly).
//! * `verify-simd` — re-validate every accepted input with the std
//!   validator and panic on mismatch; off by default.

#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]
// `deny`, not `warn`: this crate's ethos is enforcement over intention, and an
// undocumented public item is the same class of failure as an unsafe block
// without its SAFETY argument. `cargo doc`-based CI would catch it too, but
// failing at `cargo check` is where it belongs.
#![deny(missing_docs)]
// SAFETY: This crate confines all `unsafe` blocks to calls to
// `String::from_utf8_unchecked`, each immediately following a full
// validation of the identical byte range (the borrowed paths need no
// `unsafe` at all, because `simdutf8` already hands back a `&str`).
//
// What is actually enforced, and by what:
//
// * `#![deny(unsafe_code)]` here means a new `unsafe` block is a compile
//   error *unless* it also carries a targeted `#[allow(unsafe_code)]`.
//   `deny` is overridable, so this alone is a speed bump, not a proof.
// * `forbid(unsafe_code)` would be a proof — it cannot be overridden — but
//   a crate that contains *any* `unsafe` cannot use it: moving the block
//   into a submodule with its own `#![allow(unsafe_code)]` fails with
//   E0453 ("allow(unsafe_code) incompatible with previous forbid"). That
//   was verified against rustc, not assumed. The alternatives would be a
//   separate workspace crate purely to hold two call sites, which this
//   crate is not worth.
// * The real enforcement is therefore `tests/unsafe_audit.rs`, which reads
//   every `.rs` file under `src/` with `std::fs` at test time, lexes it with
//   `proc_macro2` (so comments and string literals cannot contribute a
//   construct), and fails if the number of `unsafe` constructs or
//   `#[allow(unsafe_code)]` attributes changes. Adding a third site therefore
//   breaks CI loudly instead of silently widening the audit scope.
//
//   It runs on every native `cargo test` job. Under Miri the two
//   tree-reading tests are skipped, because Miri forbids filesystem access in
//   its default isolation — and skipping them is what lets the Miri job run
//   *without* `force-std`, so the two `unsafe` conversions are actually
//   executed under the UB checker rather than routed around. The split is
//   therefore: the count invariant is enforced by the non-Miri jobs, the
//   conversions themselves by Miri.
#![deny(unsafe_code)]
extern crate alloc;

use alloc::string::FromUtf8Error;
use alloc::string::String;
use alloc::vec::Vec;

/// Minimum input length for the SIMD path.
///
/// Inputs strictly shorter than this threshold are validated with the
/// standard library's validator instead. This is the *minimum* length for
/// the SIMD path, not a cutoff above which SIMD is guaranteed to win; the
/// actual win depends on content density (multi-byte vs ASCII) and CPU
/// features. Pass `0` as
/// the threshold to [`from_utf8_with_threshold`] to consider the SIMD
/// path for all inputs, or `usize::MAX` to force the std path for all
/// inputs.
///
/// The default of 64 is an empirical starting point measured on modern
/// hardware; tune it for your data and target features with the
/// benchmark harness.
pub const MIN_SIMD_LEN: usize = 64;

/// Convert `bytes` to a [`String`] using SIMD-accelerated UTF-8
/// validation.
///
/// This is a drop-in replacement for [`String::from_utf8`]: the
/// success and failure behavior are identical, including the error type
/// and the error fields. On failure the original `Vec<u8>` is returned
/// inside the error via [`String::from_utf8`]'s `FromUtf8Error`.
///
/// See the crate-level documentation for performance characteristics and
/// the threshold semantics.
///
/// # Examples
///
/// ```
/// use simd_string_from_utf8::from_utf8;
///
/// // Valid UTF-8 → String, zero-copy.
/// let s: String = from_utf8("你好".as_bytes().to_vec()).unwrap();
/// assert_eq!(s, "你好");
/// ```
// `#[inline(always)]` because this is a three-line dispatch whose entire value
// is being folded into the caller; see the note on `from_utf8_with_threshold`.
#[inline(always)]
pub fn from_utf8(bytes: Vec<u8>) -> Result<String, FromUtf8Error> {
    // Route through the threshold API so that the `force-std` feature is
    // honored uniformly.
    from_utf8_with_threshold(bytes, MIN_SIMD_LEN)
}

/// Convert `bytes` to a [`String`], using SIMD validation only when
/// `bytes.len() >= min_simd_len`.
///
/// This is the same as [`from_utf8`] with the threshold overridden.
/// Pass `0` to always use the SIMD path; pass `usize::MAX` to always
/// use the std path.
///
/// # Examples
///
/// ```
/// use simd_string_from_utf8::from_utf8_with_threshold;
///
/// let bytes = "hi".as_bytes().to_vec();
/// let s = from_utf8_with_threshold(bytes, 0).unwrap();
/// assert_eq!(s, "hi");
/// ```
/// `#[inline(always)]` here is load-bearing, not decoration: `from_utf8` calls
/// this with `MIN_SIMD_LEN` as a constant, and inlining is what lets LLVM fold
/// `bytes.len() >= min_simd_len` into a single compare on the hot dispatch
/// path. A caller passing a runtime threshold keeps the dynamic compare, which
/// is expected.
///
/// It is `always`, not the plain `#[inline]` hint, on purpose: the whole
/// small-buffer story rests on this dispatch collapsing to one compare, and
/// `#[inline]` is only a suggestion that LLVM weighs against its inlining
/// budget (`opt-level = z`, `panic = "abort"` profiles, or a caller that
/// inlines enough already can all decline it). The body is ~10 lines with
/// exactly two callers in this crate, so the binary-size risk is nil.
#[inline(always)]
pub fn from_utf8_with_threshold(
    bytes: Vec<u8>,
    min_simd_len: usize,
) -> Result<String, FromUtf8Error> {
    // Route through the SIMD-or-std dispatcher, which knows whether the
    // SIMD path is compiled in at all (feature `force-std`).
    //
    // The SIMD validator wins big on multi-byte-dense input (CJK, emoji,
    // mixed text) from ~128 B upward (the first unambiguous win in the
    // measured threshold table; 64 B is still a tie), ties std on short
    // inputs, and is at parity with std's SWAR path on SSE2-only hosts — so
    // the only routing rule needed is a length threshold.
    //
    // Deliberately no early `bytes.is_empty()` fast path: `String::from_utf8`
    // on an empty `Vec` preserves its capacity (`Vec::with_capacity(64)`
    // truncated to length 0 keeps that allocation), whereas `String::new()`
    // would silently drop it. Verified, not assumed — the nanosecond saved is
    // not worth handing callers back a deallocated buffer they had sized.
    let use_simd = !crate::force_std_enabled() && bytes.len() >= min_simd_len;
    if use_simd {
        match crate::simd_validate_compat(&bytes) {
            Ok(_) => {
                // `verify-simd`'s documented contract is "re-validate every
                // *accepted* input", and this is the primary acceptance path
                // (the one that reaches `from_utf8_unchecked`), so it must be
                // checked here. The rejection path below gets its check for
                // free from the std pass it already runs, but the success
                // path has no such pass.
                #[cfg(feature = "verify-simd")]
                assert!(
                    core::str::from_utf8(&bytes).is_ok(),
                    "SIMD accepted input that std rejects (owned path)"
                );
                // SAFETY: `simd_validate_compat` just validated the entire
                // byte range via the SIMD path; on success the bytes are
                // guaranteed to be valid UTF-8, so `from_utf8_unchecked` is
                // sound. Under `verify-simd` the assert above has just
                // confirmed that with the std validator as well.
                #[allow(unsafe_code)]
                let result = unsafe { Ok(String::from_utf8_unchecked(bytes)) };
                return result;
            }
            // The SIMD verdict was "invalid". Re-validate with std, which is
            // also guaranteed to reject the bytes: we need that pass to
            // construct the standard `FromUtf8Error` (its constructor is not
            // public). Kept out of line so the hot path's I-cache footprint
            // stays small — for well-formed workloads this branch never runs.
            //
            // Under `verify-simd` this pass doubles as the cross-check of the
            // SIMD error fields, so verification costs no *third* pass.
            Err(simd_err) => return from_utf8_rejected(bytes, simd_err),
        }
    }
    // Below the threshold, or `force-std`: std is the *intended* path,
    // not a redundant re-validation.
    String::from_utf8(bytes)
}

/// Build the standard `FromUtf8Error` for bytes the SIMD path rejected.
///
/// `FromUtf8Error` cannot be constructed from parts, so this necessarily
/// re-runs the std validator.
///
/// `#[inline(never)]` keeps the second pass out of the hot caller's inlined
/// footprint, which is the structural reason for the split. Deliberately
/// **not** `#[cold]`: that would also mark the call site as
/// predicted-not-taken, which is right for the valid-heavy workloads this
/// crate targets but wrong for every call in the invalid-heavy ones (a log
/// scrubber, a JSON parser meeting malformed input) — and the `error_position`
/// benchmark rows exist precisely because that mix is real. Branch
/// predictability here is workload-dependent, so no hint is better than a
/// misleading one.
///
/// The two-pass cost is a **lower bound**, not a missed optimisation: both
/// `core::str::Utf8Error` and `FromUtf8Error` keep their fields private and
/// expose no constructor, so the only way to obtain one is to let std build it
/// from the offending bytes. There is no public way to fill one in from the
/// SIMD-reported position, and transmuting the layout is UB (the layout is not
/// a stability contract). Both passes fail early, so the bound is 2 · O(p)
/// where `p` is the position of the first bad byte.
#[inline(never)]
fn from_utf8_rejected(
    bytes: Vec<u8>,
    simd_err: simdutf8::compat::Utf8Error,
) -> Result<String, FromUtf8Error> {
    let result = String::from_utf8(bytes);
    #[cfg(feature = "verify-simd")]
    match &result {
        // The std pass we just performed *is* the cross-check for these
        // bytes, so compare its error fields here rather than paying for an
        // extra validation pass inside `simd_validate_compat`.
        Err(e) => assert_error_parity(simd_err, e.utf8_error(), "from_utf8 rejection"),
        Ok(_) => panic!("SIMD rejected input that std accepts"),
    }
    #[cfg(not(feature = "verify-simd"))]
    let _ = simd_err;
    result
}

/// Convert `bytes` to a [`String`] using only the standard library's
/// validator.
///
/// Useful for differential testing and for callers that want to skip
/// the SIMD path unconditionally.
#[inline]
pub fn from_utf8_std(bytes: Vec<u8>) -> Result<String, FromUtf8Error> {
    String::from_utf8(bytes)
}

/// Validate a borrowed byte slice and reinterpret it as `&str`.
///
/// The borrowed counterpart of [`from_utf8`]: no `Vec` is needed and
/// **neither** path allocates. Use this when the buffer stays alive (a
/// socket buffer, a `&buf[..n]` window, a memory-mapped file) and you only
/// need the validated `&str`.
///
/// The error is [`core::str::Utf8Error`] — the same type and the same
/// `valid_up_to()` / `error_len()` fields as `core::str::from_utf8`
/// reports — because [`FromUtf8Error`] can only be built by consuming a
/// `Vec<u8>`. On the failing path the std validator runs once to produce
/// it, so a rejection costs one extra scalar pass.
///
/// # Examples
///
/// ```
/// use simd_string_from_utf8::from_utf8_slice;
///
/// let buf = String::from("你好, borrowed");
/// let s: &str = from_utf8_slice(buf.as_bytes()).unwrap();
/// assert_eq!(s, "你好, borrowed");
///
/// let err = from_utf8_slice(&[0xC0, 0x80]).unwrap_err();
/// assert_eq!(err.valid_up_to(), 0);
/// ```
#[inline]
pub fn from_utf8_slice(bytes: &[u8]) -> Result<&str, core::str::Utf8Error> {
    from_utf8_slice_with_threshold(bytes, MIN_SIMD_LEN)
}

/// Validate a borrowed byte slice with SIMD only when
/// `bytes.len() >= min_simd_len`.
///
/// The borrowed counterpart of [`from_utf8_with_threshold`], so the same
/// override idioms work on both: `0` always takes the SIMD path, and
/// `usize::MAX` deterministically forces the std path (no buffer can be
/// that long).
///
/// # Examples
///
/// ```
/// use simd_string_from_utf8::from_utf8_slice_with_threshold;
///
/// let s = from_utf8_slice_with_threshold(b"hi", 0).unwrap();
/// assert_eq!(s, "hi");
/// assert!(from_utf8_slice_with_threshold(b"hi", usize::MAX).is_ok());
/// ```
#[inline]
pub fn from_utf8_slice_with_threshold(
    bytes: &[u8],
    min_simd_len: usize,
) -> Result<&str, core::str::Utf8Error> {
    let use_simd = !crate::force_std_enabled() && bytes.len() >= min_simd_len;
    if use_simd {
        match crate::simd_validate_compat(bytes) {
            // The validated `&str` from the compat tier *is* the conversion
            // result here — return it directly instead of discarding it and
            // re-deriving the same thing with `from_utf8_unchecked`. That
            // keeps the borrow path free of `unsafe` entirely.
            Ok(s) => {
                #[cfg(feature = "verify-simd")]
                assert!(
                    core::str::from_utf8(bytes).is_ok(),
                    "SIMD accepted input that std rejects"
                );
                Ok(s)
            }
            // Rejection: std's error type is what this function promises, so
            // pay one scalar pass to build it (the cross-check for free).
            Err(simd_err) => {
                let std_result = core::str::from_utf8(bytes);
                #[cfg(feature = "verify-simd")]
                match &std_result {
                    Err(std_err) => assert_error_parity(simd_err, *std_err, "from_utf8_slice"),
                    Ok(_) => panic!("SIMD rejected input that std accepts"),
                }
                #[cfg(not(feature = "verify-simd"))]
                let _ = simd_err;
                std_result
            }
        }
    } else {
        core::str::from_utf8(bytes)
    }
}

/// Validate a borrowed byte slice with the SIMD validator only.
///
/// The borrowed counterpart of [`from_utf8_simd`]: no allocation on either
/// path, and no *length-based* std fallback (SIMD runs for every input,
/// however short). Honors the `force-std` feature like every other entry
/// point.
///
/// "SIMD only" refers to the routing decision, not to a guarantee that std
/// never runs: a rejection still costs one std pass, because the promised
/// error type is [`core::str::Utf8Error`] and only std can build it.
///
/// # Examples
///
/// ```
/// use simd_string_from_utf8::from_utf8_slice_simd;
///
/// assert_eq!(from_utf8_slice_simd(b"ok").unwrap(), "ok");
/// assert!(from_utf8_slice_simd(&[0xC0, 0x80]).is_err());
/// ```
#[inline]
pub fn from_utf8_slice_simd(bytes: &[u8]) -> Result<&str, core::str::Utf8Error> {
    if !crate::force_std_enabled() {
        match crate::simd_validate_compat(bytes) {
            // Return the validated `&str` from the compat tier directly —
            // no `unsafe` needed on the borrow path.
            Ok(s) => {
                #[cfg(feature = "verify-simd")]
                assert!(
                    core::str::from_utf8(bytes).is_ok(),
                    "SIMD accepted input that std rejects"
                );
                return Ok(s);
            }
            // Rejection: std's error type is what this function promises, so
            // pay one scalar pass to build it (and cross-check for free).
            Err(simd_err) => {
                let std_result = core::str::from_utf8(bytes);
                #[cfg(feature = "verify-simd")]
                match &std_result {
                    Err(std_err) => assert_error_parity(simd_err, *std_err, "from_utf8_slice_simd"),
                    Ok(_) => panic!("SIMD rejected input that std accepts"),
                }
                #[cfg(not(feature = "verify-simd"))]
                let _ = simd_err;
                return std_result;
            }
        }
    }
    core::str::from_utf8(bytes)
}

/// Validate a borrowed byte slice in a **single** pass, reporting the error
/// position without going through std.
///
/// [`from_utf8_slice_simd`] promises [`core::str::Utf8Error`], which only std
/// can construct — so on rejection it pays one extra (fail-early) validation
/// pass. This function takes the other trade: the error type is
/// [`SliceInvalidUtf8`], which carries the same `valid_up_to()` /
/// `error_len()` fields straight from the SIMD validator, so a rejection costs
/// one pass total instead of two.
///
/// The bytes are borrowed either way, so no allocation happens on any path.
/// Choose by workload: valid-heavy or position-insensitive callers want
/// [`from_utf8_slice_simd`] (std's error type composes with existing code);
/// invalid-heavy callers want this one.
///
/// The one-pass claim applies to default builds only: under the
/// `verify-simd` feature a rejection additionally runs
/// `core::str::from_utf8` to cross-check the reported `valid_up_to` /
/// `error_len` against std, so that configuration costs two passes on
/// rejection by design.
///
/// There is deliberately no `..._with_threshold` variant: this function is
/// already the "I measured my workload and chose the specialised trade" entry
/// point, and a threshold would only re-introduce the dispatcher decision it
/// exists to bypass. Callers who want threshold control want
/// [`from_utf8_slice_with_threshold`] instead.
///
/// # Examples
///
/// ```
/// use simd_string_from_utf8::from_utf8_slice_simd_single_pass;
///
/// assert_eq!(from_utf8_slice_simd_single_pass(b"ok").unwrap(), "ok");
///
/// let err = from_utf8_slice_simd_single_pass(&[0x41, 0xED, 0xA0, 0x80]).unwrap_err();
/// assert_eq!(err.valid_up_to(), 1); // the lone `A` is fine, the surrogate is not
/// // `ED` only allows 0x80..=0x9F next (to exclude surrogates), so the very
/// // next byte is already wrong and the bad sequence is 1 byte long.
/// assert_eq!(err.error_len(), Some(1));
/// ```
#[inline]
pub fn from_utf8_slice_simd_single_pass(bytes: &[u8]) -> Result<&str, SliceInvalidUtf8> {
    if crate::force_std_enabled() {
        // No SIMD path compiled in; std is still exactly one pass.
        return core::str::from_utf8(bytes).map_err(SliceInvalidUtf8::from);
    }

    match crate::simd_validate_compat(bytes) {
        // `simdutf8`'s `Ok(&str)` already is the conversion: no `unsafe`.
        Ok(s) => {
            #[cfg(feature = "verify-simd")]
            assert!(
                core::str::from_utf8(bytes).is_ok(),
                "SIMD accepted input that std rejects (slice single-pass)"
            );
            Ok(s)
        }
        Err(simd_err) => {
            #[cfg(feature = "verify-simd")]
            {
                let std_err =
                    core::str::from_utf8(bytes).expect_err("SIMD rejected input that std accepts");
                assert_error_parity(simd_err, std_err, "from_utf8_slice_simd_single_pass");
            }
            Err(SliceInvalidUtf8::new(
                simd_err.valid_up_to(),
                simd_err.error_len(),
            ))
        }
    }
}

/// Error returned by [`from_utf8_slice_simd_single_pass`].
///
/// The borrowed counterpart of [`InvalidUtf8`]: identical position
/// information, but the bytes are not owned (the caller still has the slice).
///
/// Deliberately `#[non_exhaustive]`: more position detail can be added later
/// without a breaking change.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceInvalidUtf8 {
    valid_up_to: usize,
    error_len: Option<usize>,
}

impl SliceInvalidUtf8 {
    /// Construct from validator-reported fields.
    pub(crate) fn new(valid_up_to: usize, error_len: Option<usize>) -> Self {
        Self {
            valid_up_to,
            error_len,
        }
    }

    /// Byte offset of the first invalid byte.
    ///
    /// Equals the slice length when the error is a trailing incomplete
    /// sequence that extends past the buffer.
    pub fn valid_up_to(&self) -> usize {
        self.valid_up_to
    }

    /// Length in bytes of the invalid sequence starting at
    /// [`valid_up_to`](Self::valid_up_to), when the validator could determine
    /// it. `None` for a sequence truncated by the end of the buffer.
    pub fn error_len(&self) -> Option<usize> {
        self.error_len
    }
}

impl core::fmt::Display for SliceInvalidUtf8 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.error_len {
            Some(len) => write!(
                f,
                "invalid UTF-8 at byte {} (invalid sequence of {} bytes)",
                self.valid_up_to, len
            ),
            None => write!(
                f,
                "invalid UTF-8 at byte {} (truncated sequence at end of buffer)",
                self.valid_up_to
            ),
        }
    }
}

impl core::error::Error for SliceInvalidUtf8 {}

impl From<core::str::Utf8Error> for SliceInvalidUtf8 {
    /// Symmetric with [`InvalidUtf8: From<FromUtf8Error>`], so a caller can
    /// funnel both `str::from_utf8` and this crate's borrowed APIs into one
    /// error type behind a single `?`.
    ///
    /// [`InvalidUtf8: From<FromUtf8Error>`]: InvalidUtf8#impl-From<FromUtf8Error>-for-InvalidUtf8
    fn from(e: core::str::Utf8Error) -> Self {
        Self::new(e.valid_up_to(), e.error_len())
    }
}

/// Convert `bytes` to a [`String`] using only the SIMD validator.
///
/// Unlike [`from_utf8`], this never falls back to the std validator,
/// even for short inputs, and the failure type is a custom
/// [`InvalidUtf8`] rather than std's `FromUtf8Error`, so the original
/// `Vec<u8>` can be recovered via [`InvalidUtf8::into_bytes`].
///
/// Honors the `force-std` feature: when that feature is enabled this
/// function is a thin wrapper around [`from_utf8_std`] (returning
/// `Ok` on valid input, `Err` on invalid input) so that Miri users
/// never hit SIMD intrinsics.
///
/// # Performance on invalid input
///
/// On invalid data, [`from_utf8`] pays for **two** validation passes (SIMD
/// rejects, then std re-validates to construct `FromUtf8Error`). Both of
/// them fail early, so an error near the start of a large buffer costs
/// almost nothing; a late error is what hurts. This function pays for
/// exactly **one** pass.
/// If your workload is dominated by invalid input and you can tolerate
/// the `InvalidUtf8` error type, use this function instead of
/// [`from_utf8`] to avoid the double-validation cost.
///
/// # Performance on short inputs
///
/// There is no length-based fallback here: SIMD runs for every input,
/// however short. Below roughly [`MIN_SIMD_LEN`] the SIMD prologue and the
/// runtime feature check dominate, and this function is measurably *slower*
/// than [`String::from_utf8`] — measured 0.8-0.9x at 4-16 B on AVX2 hardware
/// (see the README's short-input table). If you cannot guarantee that inputs
/// are large, prefer [`from_utf8`], which routes short buffers to std.
///
/// # Examples
///
/// ```
/// use simd_string_from_utf8::from_utf8_simd;
///
/// let bytes = "ok".as_bytes().to_vec();
/// let s = from_utf8_simd(bytes).unwrap();
/// assert_eq!(s, "ok");
///
/// let err = from_utf8_simd(vec![0xC0, 0x80]).unwrap_err();
/// assert_eq!(err.into_bytes(), [0xC0, 0x80]);
/// ```
#[inline]
pub fn from_utf8_simd(bytes: Vec<u8>) -> Result<String, InvalidUtf8> {
    if crate::force_std_enabled() {
        // Pure-std path: no `unsafe`, and the conversion into `InvalidUtf8`
        // is the public `From` impl rather than duplicated field plumbing.
        match String::from_utf8(bytes) {
            Ok(s) => Ok(s),
            Err(e) => Err(e.into()),
        }
    } else {
        match crate::simd_validate_compat(&bytes) {
            Ok(_) => {
                #[cfg(feature = "verify-simd")]
                assert!(
                    core::str::from_utf8(&bytes).is_ok(),
                    "SIMD accepted input that std rejects"
                );
                // SAFETY: `simd_validate_compat` (compat tier) just
                // validated the entire byte range; on success the bytes
                // are valid UTF-8.
                #[allow(unsafe_code)]
                let result = unsafe { Ok(String::from_utf8_unchecked(bytes)) };
                result
            }
            Err(utf8_err) => {
                // `simdutf8::compat::Utf8Error` exposes `valid_up_to()` and
                // `error_len()` directly — both match the values that
                // `std::string::FromUtf8Error` reports.
                #[cfg(feature = "verify-simd")]
                {
                    // This function has no std pass of its own, so under
                    // verification it pays one to prove the fields agree.
                    let std_err = core::str::from_utf8(&bytes)
                        .expect_err("SIMD rejected input that std accepts");
                    assert_error_parity(utf8_err, std_err, "from_utf8_simd");
                }
                let valid_up_to = utf8_err.valid_up_to();
                let error_len = utf8_err.error_len();
                Err(InvalidUtf8::from_compat(bytes, valid_up_to, error_len))
            }
        }
    }
}

/// Error type returned by [`from_utf8_simd`].
///
/// Holds the original `Vec<u8>` that failed validation, plus the
/// `valid_up_to` / `error_len` position information reported by the
/// SIMD validator. Those fields come from the `compat` tier, which fails
/// early but costs slightly more than `basic` even on valid input (it
/// checks each chunk for errors as it goes).
///
/// This struct is `#[non_exhaustive]` so that future fields can be
/// added without a breaking change.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidUtf8 {
    bytes: Vec<u8>,
    valid_up_to: usize,
    error_len: Option<usize>,
}

impl InvalidUtf8 {
    /// Create an `InvalidUtf8` with the validator-reported error
    /// position.
    ///
    /// Used by the `compat`-tier SIMD path and by the `force-std`
    /// fallback, which extracts the same fields from
    /// `std::str::Utf8Error`.
    pub(crate) fn from_compat(
        bytes: Vec<u8>,
        valid_up_to: usize,
        error_len: Option<usize>,
    ) -> Self {
        Self {
            bytes,
            valid_up_to,
            error_len,
        }
    }

    /// Recover the original, unvalidated byte sequence.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Borrow the original, unvalidated byte sequence.
    ///
    /// The non-consuming counterpart of [`into_bytes`](Self::into_bytes).
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Byte offset of the first invalid byte, as reported by the
    /// validator. Equals `self.bytes.len()` when the error is a
    /// trailing incomplete sequence that extends past the buffer.
    pub fn valid_up_to(&self) -> usize {
        self.valid_up_to
    }

    /// Length in bytes of the invalid sequence starting at
    /// [`valid_up_to`](Self::valid_up_to), if the validator could
    /// determine it. `None` when the sequence extends past the end of
    /// the buffer (truncated multi-byte character).
    pub fn error_len(&self) -> Option<usize> {
        self.error_len
    }
}

impl From<FromUtf8Error> for InvalidUtf8 {
    /// Convert std's error into this crate's, preserving position fields.
    ///
    /// Bridges the two halves of the API: a caller that has an
    /// `InvalidUtf8` from [`from_utf8_simd`] and one that has a
    /// `FromUtf8Error` from [`from_utf8`] can funnel both into one error
    /// type (e.g. with `?` and a single `impl From` chain).
    fn from(e: FromUtf8Error) -> Self {
        let utf8_err = e.utf8_error();
        Self::from_compat(e.into_bytes(), utf8_err.valid_up_to(), utf8_err.error_len())
    }
}

// NOTE for future contributors: the reverse conversion
// (`From<InvalidUtf8> for FromUtf8Error`) is **impossible** in this crate.
// `FromUtf8Error` has no public constructor — only accessors
// (`as_bytes`, `into_bytes`, `utf8_error`) — so std would have to expose one.
// That is also why `from_utf8_rejected` has to re-run the std validator on
// rejection instead of rebuilding the error from the SIMD error position. Do
// not spend time trying to encode it by transmuting the layout.

impl AsRef<[u8]> for InvalidUtf8 {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl core::fmt::Display for InvalidUtf8 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // The "invalid UTF-8" prefix is load-bearing: it is what callers grep
        // for and what `invalid_utf8_is_a_boxed_error` asserts. Report the
        // error *shape* too, since `valid_up_to` alone cannot tell a malformed
        // sequence from a buffer that simply ends mid-character — that
        // distinction is exactly what `error_len()` exists to expose.
        match self.error_len {
            Some(len) => write!(
                f,
                "invalid UTF-8 at byte {} (invalid sequence of {} bytes, buffer of {} bytes)",
                self.valid_up_to,
                len,
                self.bytes.len()
            ),
            None => write!(
                f,
                "invalid UTF-8 at byte {} (truncated sequence at end of {}-byte buffer)",
                self.valid_up_to,
                self.bytes.len()
            ),
        }
    }
}

// `core::error::Error` has been stable since Rust 1.81 and is available
// in `no_std` environments, so we implement it unconditionally.
impl core::error::Error for InvalidUtf8 {}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// True when the `force-std` feature is enabled.
#[inline]
const fn force_std_enabled() -> bool {
    cfg!(feature = "force-std")
}

/// Run the SIMD validator over `slice`.
///
/// Uses the `compat` tier of `simdutf8`. The `basic` tier looks like the
/// natural choice for paths that discard the error position, so it was
/// measured (`examples/tier_compare.rs`): on valid input `basic` is only
/// 0-5% faster than `compat`, while `compat` fails early — 0.65 us vs 58 us
/// on a 1 MB buffer whose first bad byte is at 1%, i.e. ~90x. A rejection
/// then still has to run std to build the error type, so `basic` would turn
/// a ~6 us rejection into ~64 us to save ~3% of the success path. `compat`
/// is the better trade everywhere in this crate.
///
/// Cross-checking lives at the call sites rather than here, because the
/// useful invariant differs per caller: callers that already run a std pass
/// (the rejection path, or the promise of a `str::Utf8Error`) compare fields
/// against it for free, while acceptance-only callers must pay one extra std
/// pass to honour `verify-simd`. Keeping it here would have double-charged
/// the first group.
///
/// `#[inline(always)]` rather than `#[inline]`: this is a one-line forwarder,
/// so a call left un-inlined here would put a call instruction in front of
/// every SIMD dispatch for no gain.
#[inline(always)]
fn simd_validate_compat(slice: &[u8]) -> core::result::Result<&str, simdutf8::compat::Utf8Error> {
    simdutf8::compat::from_utf8(slice)
}

/// Assert that the SIMD validator and std agree on an invalid input's error
/// fields.
///
/// Disagreement here means a per-backend dispatch difference or a genuine
/// kernel bug, so it panics. Runs in release builds too (it is a plain
/// `assert!`, not `debug_assert!`), which is what makes
/// `cargo bench --features verify-simd` meaningful. Only compiled under
/// `verify-simd`, so normal builds carry none of it.
#[cfg(feature = "verify-simd")]
#[cold]
#[inline(never)]
fn assert_error_parity(
    simd_err: simdutf8::compat::Utf8Error,
    std_err: core::str::Utf8Error,
    what: &str,
) {
    assert_eq!(
        simd_err.valid_up_to(),
        std_err.valid_up_to(),
        "{what}: SIMD and std valid_up_to disagree"
    );
    assert_eq!(
        simd_err.error_len(),
        std_err.error_len(),
        "{what}: SIMD and std error_len disagree"
    );
}
