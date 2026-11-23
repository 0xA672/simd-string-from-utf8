//! Source-level audit of the crate's `unsafe` scope.
//!
//! Why not `#![forbid(unsafe_code)]`: a crate that contains any `unsafe`
//! cannot use it. Moving the blocks into a submodule with its own
//! `#![allow(unsafe_code)]` fails with E0453 ("allow(unsafe_code)
//! incompatible with previous forbid") — verified against rustc, not assumed.
//! The alternative (a second workspace crate that exists only to host two
//! calls) is disproportionate for this crate.
//!
//! So the invariant is enforced here instead, and this test runs on every
//! `cargo test` — including under Miri, MSRV, and `--release`. Adding a third
//! `unsafe` site, or dropping a SAFETY comment, fails CI loudly.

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

        for (idx, line) in lines.iter().enumerate() {
            // Count real attributes, not prose that mentions them (the
            // crate-level safety comment quotes the attribute twice).
            if line.trim() == "#[allow(unsafe_code)]" {
                allow_attrs += 1;
            }

            if !line.contains("unsafe {") {
                continue;
            }
            unsafe_sites += 1;

            let start = idx.saturating_sub(SAFETY_LOOKBACK);
            let window = &lines[start..idx];
            assert!(
                window.iter().any(|l| l.contains("// SAFETY:")),
                "{}:{}: `unsafe` block has no `// SAFETY:` comment within \
                 {SAFETY_LOOKBACK} lines — every unsafe site must carry its \
                 soundness argument\n{}",
                file.display(),
                idx + 1,
                line
            );
            assert!(
                window.iter().any(|l| l.trim() == "#[allow(unsafe_code)]"),
                "{}:{}: `unsafe` block is not gated by a targeted \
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
