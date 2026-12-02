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
//! The scan is **token-based**, not line-based: `proc-macro2` lexes the file,
//! so comments (line, block and doc), string literals and raw strings can
//! never contribute an `unsafe` token. A line scan has to re-implement Rust's
//! lexical grammar to get that right — and it does get it wrong: prose such as
//! `/// quotes unsafe fn from_utf8_unchecked` or a `const MSG: &str = "call
//! unsafe fn …"` in this very crate would have been counted as a third site
//! and failed CI with a message pointing at the wrong line.
//!
//! Scope is `src/` only, deliberately: benches, examples and the fuzz target
//! are not part of the published library's safety surface (the fuzz crate is a
//! separate manifest and never ships).
//!
//! One deliberate asymmetry in the `#[allow(unsafe_code)]` half of the check:
//! that count is matched on whole *lines* (after stripping `//` comments), so
//! an attribute written inside a `/* … */` block comment is counted anyway and
//! the test fails with "the number of `#[allow(unsafe_code)]` attributes
//! changed". That is the right direction to fail — a false positive is loud and
//! trivially fixed, whereas a false negative would quietly loosen the audit —
//! so do not "fix" it by loosening the match.
//!
//! The two tree-reading tests are `#[cfg_attr(miri, ignore)]` because they read
//! the source tree with `std::fs`, which Miri forbids under its default
//! isolation. That is intentional: skipping them is what lets `cargo +nightly
//! miri test` run *without* `force-std`, so the crate's two `unsafe`
//! conversions are actually executed under the UB checker instead of being
//! routed around. The lexer tests below touch no filesystem and do run under
//! Miri.

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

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
/// Only used for comparing *attribute* lines, where the whole line is the
/// pattern. Tokenization handles the harder lexical cases.
fn strip_line_comment(line: &str) -> &str {
    match line.find("//") {
        Some(at) => &line[..at],
        None => line,
    }
}

/// Append every token in `stream` to `out` in source order, descending into
/// every delimiter group.
///
/// Descending matters: the crate's `unsafe` blocks are statements inside
/// function bodies, i.e. inside a brace-delimited group token. A top-level scan
/// would find nothing and quietly assert a count of zero.
fn flatten(stream: TokenStream, out: &mut Vec<TokenTree>) {
    for token in stream {
        let nested = match &token {
            TokenTree::Group(group) => Some(group.stream()),
            _ => None,
        };
        // Push before descending: a group token has to stay adjacent to the
        // keyword that precedes it (`unsafe` + brace group), otherwise the
        // group's *contents* would come between the two.
        out.push(token);
        if let Some(stream) = nested {
            flatten(stream, out);
        }
    }
}

/// 1-based line numbers of every `unsafe` construct in `source`.
///
/// Counts the shapes that add unsafe *surface* to a crate which denies
/// `unsafe_code`: `unsafe { … }` (any brace group), `unsafe fn`, `unsafe impl`,
/// `unsafe trait`, `unsafe extern` (an `unsafe extern` block is where foreign
/// items are declared, and `unsafe extern "C" fn` is an unsafe function
/// definition), and the edition-2024 attribute forms `#[unsafe(no_mangle)]`,
/// `#[unsafe(export_name = …)]`, `#[unsafe(link_section = …)]` — a
/// parenthesized group after `unsafe`, which is the one shape that adds unsafe
/// surface without a brace. `unsafe_code` and friends are single identifiers,
/// so they never match.
fn unsafe_construct_lines(source: &str, file: &Path) -> Vec<usize> {
    let stream = TokenStream::from_str(source).unwrap_or_else(|e| {
        panic!(
            "{}: could not tokenize source ({e}) — the audit needs a lexable \
             file, so a parse failure must be fixed rather than skipped",
            file.display()
        )
    });

    let mut tokens = Vec::new();
    flatten(stream, &mut tokens);

    let mut lines = Vec::new();
    for (at, token) in tokens.iter().enumerate() {
        let TokenTree::Ident(ident) = token else {
            continue;
        };
        if ident != "unsafe" {
            continue;
        }
        let Some(next) = tokens.get(at + 1) else {
            continue;
        };
        let is_construct = match next {
            TokenTree::Ident(keyword) => {
                matches!(
                    keyword.to_string().as_str(),
                    "fn" | "impl" | "trait" | "extern"
                )
            }
            // `unsafe(x)` is not legal in expression position, so accepting a
            // parenthesized group has no false-positive class here: it counts
            // only the edition-2024 attribute shape `#[unsafe(no_mangle)]`,
            // `#[unsafe(export_name = …)]`, `#[unsafe(link_section = …)]` —
            // all of which add unsafe surface that `deny(unsafe_code)` makes
            // an error to write without a targeted allow.
            TokenTree::Group(group) => {
                matches!(group.delimiter(), Delimiter::Brace | Delimiter::Parenthesis)
            }
            _ => false,
        };
        if is_construct {
            lines.push(ident.span().start().line);
        }
    }
    lines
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

        // Attributes are code, so the whole-line pattern is exact here; this
        // cannot be fooled by prose that merely mentions the attribute.
        for raw in &lines {
            if strip_line_comment(raw).trim() == "#[allow(unsafe_code)]" {
                allow_attrs += 1;
            }
        }

        for line_no in unsafe_construct_lines(&text, file) {
            unsafe_sites += 1;
            let idx = line_no - 1;
            let raw = lines[idx];
            let start = idx.saturating_sub(SAFETY_LOOKBACK);
            let window = &lines[start..idx];
            assert!(
                window.iter().any(|l| l.contains("// SAFETY:")),
                "{}:{}: `unsafe` construct has no `// SAFETY:` comment within \
                 {SAFETY_LOOKBACK} lines — every unsafe site must carry its \
                 soundness argument\n{}",
                file.display(),
                line_no,
                raw
            );
            assert!(
                window
                    .iter()
                    .any(|l| strip_line_comment(l).trim() == "#[allow(unsafe_code)]"),
                "{}:{}: `unsafe` construct is not gated by a targeted \
                 `#[allow(unsafe_code)]` (the crate denies `unsafe_code`)",
                file.display(),
                line_no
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

/// Regression test for the false positive class this scanner used to have:
/// `unsafe` appearing only inside comments, doc prose or string literals is
/// not unsafe surface and must not be counted.
#[test]
fn audit_ignores_unsafe_in_comments_and_literals() {
    let snippet = r##"
        /// Doc prose quoting `unsafe fn from_utf8_unchecked`.
        const MSG: &str = "call unsafe fn only after validation";
        const RAW: &str = r#"unsafe impl Send for X {}"#;
        const BYTES: &[u8] = b"unsafe trait";
        /* block comment: unsafe { } */
        /* nested /* unsafe extern "C" { */ comment */
        // line comment: unsafe { }
        fn takes_a_char() -> char { 'u' }
    "##;
    let found = unsafe_construct_lines(snippet, Path::new("<snippet>"));
    assert!(
        found.is_empty(),
        "prose/literal `unsafe` was counted as a construct on lines {found:?}"
    );
}

/// The counter must still see every real shape, including the ones the old
/// line heuristic matched only by luck (`unsafe{` with no space),
/// `unsafe extern`, which it matched not at all, and the edition-2024
/// `#[unsafe(attr)]` form, which adds unsafe surface through a *parenthesized*
/// group rather than a brace.
#[test]
fn audit_detects_every_unsafe_construct_shape() {
    let snippet = r#"
        fn block() { unsafe { core::hint::unreachable_unchecked() } }
        unsafe fn item() {}
        unsafe{trait Marker {}}
        unsafe impl Send for Marker {}
        unsafe extern "C" { fn foreign(); }
        #[unsafe(no_mangle)] fn exported() {}
        #[unsafe(export_name = "renamed")] static S: u8 = 0;
        const NOT_A_SITE: &str = "unsafe fn";
    "#;
    assert_eq!(
        unsafe_construct_lines(snippet, Path::new("<snippet>")),
        vec![2, 3, 4, 5, 6, 7, 8]
    );
}
