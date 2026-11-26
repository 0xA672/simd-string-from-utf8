//! Source-level audit of the crate's `unsafe` scope.
//!
//! Why not `#![forbid(unsafe_code)]`: a crate that contains any `unsafe`
//! cannot use it. Moving the blocks into a submodule with its own
//! `#![allow(unsafe_code)]` fails with E0453 ("allow(unsafe_code)
//! incompatible with previous forbid") — verified against rustc, not assumed.
//! The alternative (a second workspace crate that exists only to host two
//! calls) is disproportionate for this crate.
//!
//! So the invariant is enforced in three layers, and this test is the backup:
//!
//! 1. `#![deny(unsafe_code)]` — a new `unsafe` needs a targeted `allow`.
//! 2. `[lints.clippy] undocumented_unsafe_blocks = "deny"` and
//!    `multiple_unsafe_ops_per_block = "deny"` — *compile-time* enforcement
//!    that every block carries a `// SAFETY:` argument and holds exactly one
//!    operation.
//! 3. This test — pins the count, so a third site is a visible review event
//!    instead of a silent widening of the audit scope.
//!
//! Scope is `src/` only, deliberately: benches, examples and the fuzz target
//! are not part of the published library's safety surface (the fuzz crate is a
//! separate manifest and never ships).
//!
//! Both tests are `#[cfg_attr(miri, ignore)]` because they read the source
//! tree with `std::fs`, which Miri forbids under its default isolation. That
//! is intentional: skipping them is what lets `cargo +nightly miri test` run
//! *without* `force-std`, so the crate's two `unsafe` conversions are actually
//! executed under the UB checker instead of being routed around.

use std::fs;
use std::path::{Path, PathBuf};

/// The audit is structural: exactly these two sites exist, both owned by the
/// same validate-then-convert invariant. Bumping these numbers is a deliberate
/// act that must be justified in review.
const EXPECTED_UNSAFE_SITES: usize = 2;
const EXPECTED_ALLOW_ATTRS: usize = 2;

/// Lines above an `unsafe` block that may hold its SAFETY comment / `allow`.
const SAFETY_LOOKBACK: usize = 12;

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read dir under src/") {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// The line with any `//`-comment (including `///` docs) removed.
///
/// Without this, a doc comment or prose that quotes `unsafe {` inflates the
/// count — and the crate-level SAFETY comment does exactly that.
fn strip_line_comment(line: &str) -> &str {
    match line.find("//") {
        Some(at) => &line[..at],
        None => line,
    }
}

/// True if `code` contains an `unsafe` construct in any of its forms:
/// `unsafe {`, `unsafe{`, `unsafe fn`, `unsafe impl`, `unsafe trait`.
///
/// A plain `contains("unsafe {")` would miss `unsafe{` (legal syntax) and all
/// three item forms — i.e. every way of adding unsafe surface that is not the
/// one shape the two existing sites happen to use.
fn mentions_unsafe_construct(code: &str) -> bool {
    let mut rest = code;
    while let Some(at) = rest.find("unsafe") {
        let after = &rest[at + "unsafe".len()..];
        let trimmed = after.trim_start();
        // `unsafe_code` and friends start with `_`, so they never match.
        if trimmed.starts_with('{')
            || trimmed.starts_with("fn")
            || trimmed.starts_with("impl")
            || trimmed.starts_with("trait")
        {
            return true;
        }
        rest = after;
    }
    false
}

#[cfg_attr(
    miri,
    ignore = "reads the source tree; Miri forbids fs access by default"
)]
#[test]
fn unsafe_scope_is_exactly_the_documented_sites() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_sources(&src, &mut files);
    files.sort();
    assert!(!files.is_empty(), "no .rs files found under {src:?}");

    let mut unsafe_sites = 0usize;
    let mut allow_attrs = 0usize;

    for file in &files {
        let text = fs::read_to_string(file).expect("read source file");
        let lines: Vec<&str> = text.lines().collect();

        for (idx, raw) in lines.iter().enumerate() {
            let code = strip_line_comment(raw);

            // Count real attributes, not prose that mentions them.
            if code.trim() == "#[allow(unsafe_code)]" {
                allow_attrs += 1;
            }

            if !mentions_unsafe_construct(code) {
                continue;
            }
            unsafe_sites += 1;

            let start = idx.saturating_sub(SAFETY_LOOKBACK);
            let window = &lines[start..idx];
            assert!(
                window.iter().any(|l| l.contains("// SAFETY:")),
                "{}:{}: `unsafe` construct has no `// SAFETY:` comment within \
                 {SAFETY_LOOKBACK} lines — every unsafe site must carry its \
                 soundness argument\n{}",
                file.display(),
                idx + 1,
                raw
            );
            assert!(
                window
                    .iter()
                    .any(|l| strip_line_comment(l).trim() == "#[allow(unsafe_code)]"),
                "{}:{}: `unsafe` construct is not gated by a targeted \
                 `#[allow(unsafe_code)]` (the crate denies `unsafe_code`)",
                file.display(),
                idx + 1
            );
        }
    }

    assert_eq!(
        unsafe_sites, EXPECTED_UNSAFE_SITES,
        "the number of `unsafe` blocks changed ({unsafe_sites} found, \
         {EXPECTED_UNSAFE_SITES} expected). This is the crate's whole audit \
         scope: justify the change here and update the crate-level SAFETY \
         comment before bumping the constant."
    );
    assert_eq!(
        allow_attrs, EXPECTED_ALLOW_ATTRS,
        "the number of `#[allow(unsafe_code)]` attributes changed \
         ({allow_attrs} found, {EXPECTED_ALLOW_ATTRS} expected)"
    );
}

/// The unsafe sites must stay inside functions whose documented precondition
/// is "the identical byte range was just validated". This pins the *shape* of
/// the invariant, not just the count: a move of either call into a helper
/// without that precondition should be a review event.
#[cfg_attr(
    miri,
    ignore = "reads the source tree; Miri forbids fs access by default"
)]
#[test]
fn unsafe_sites_are_in_the_two_conversion_paths() {
    let lib = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lib.rs"))
        .expect("read lib.rs");

    // Both sites call `from_utf8_unchecked` on a Vec that was just validated.
    let conversions = lib.matches("String::from_utf8_unchecked(bytes)").count();
    assert_eq!(
        conversions, EXPECTED_UNSAFE_SITES,
        "expected exactly {EXPECTED_UNSAFE_SITES} validated `String::from_utf8_unchecked` \
         conversions, found {conversions}"
    );

    // The borrow paths must not need `unsafe` at all: simdutf8 already hands
    // back a `&str` there. This is the assertion that would have caught the
    // original redundant `from_utf8_unchecked` in the slice APIs.
    assert!(
        !lib.contains("core::str::from_utf8_unchecked"),
        "a borrowed path reintroduced `core::str::from_utf8_unchecked`; \
         `simdutf8`'s `Ok(&str)` already is the conversion, so no `unsafe` is needed"
    );
}
