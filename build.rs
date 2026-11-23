//! Build-time feature-combination diagnostics.
//!
//! `force-std` disables the SIMD path entirely, so `verify-simd` — whose
//! whole job is cross-checking SIMD verdicts against std — has nothing left
//! to check. Enabling both is therefore a silent no-op, which is exactly the
//! kind of "I think I'm verifying" trap a safety crate should not have.
//!
//! Why a warning and not `compile_error!`: this project's own compatibility
//! matrix is `--all-features` (clippy, doc, `cargo test --all-features`) and
//! `[package.metadata.docs.rs] all-features = true`, so a hard error would
//! break every one of those — punishing the wrong audience. A build-script
//! warning fires for the person who actually asked for the contradictory
//! pair while leaving the "compile every feature" workflows intact.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");

    let force_std = std::env::var_os("CARGO_FEATURE_FORCE_STD").is_some();
    let verify_simd = std::env::var_os("CARGO_FEATURE_VERIFY_SIMD").is_some();

    if force_std && verify_simd {
        println!(
            "cargo::warning=features `force-std` and `verify-simd` are both enabled. \
             `force-std` removes the SIMD path, so `verify-simd` has nothing to cross-check \
             and is a no-op in this build. Enable them separately: `verify-simd` alone, or \
             `force-std` alone."
        );
    }
}
