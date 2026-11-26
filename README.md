# simd-string-from-utf8

SIMD-accelerated drop-in replacement for `String::from_utf8`, built on
[the `simdutf8` crate][simdutf8] with a standard-library fallback for
short inputs.

## What it does

`String::from_utf8` is two steps:

1. Validate the bytes are legal UTF-8.
2. On success, reinterpret the `Vec<u8>` as a `String` (zero copy).

Step 2 is already free. This crate accelerates step 1 using SIMD, then
calls `String::from_utf8_unchecked` to complete the conversion without a
second copy. For inputs ≥ `MIN_SIMD_LEN` (default 64 bytes) the SIMD
validator runs; below that the std validator runs, because its
byte-at-a-time path wins on small buffers.

## When it is faster

Honest benchmarks from the `criterion` suite. Test environment:
**Intel Core i5-11300H** (11th-gen, SSE2 / SSE4.2 / AVX2), x86-64,
`[profile.bench] lto = true, codegen-units = 1`, default features,
`sample_size(100)`. simdutf8 0.1.5's runtime dispatch covers
**SSE2 / SSE4.2 / AVX2 only** — its AVX-512 kernel exists only on upstream
master and needs Rust ≥ 1.89, so on this CPU the benchmark exercised the
**AVX2** kernel. Every number below is an AVX2 number.

Median times (lower is better; "std" = `from_utf8_std`, "simd" =
`from_utf8` routed through the SIMD threshold, "simd_only" =
`from_utf8_simd` single-pass). "speedup" is `std / simd` — **above 1.0
means the SIMD path won, below 1.0 means std won**:

| content | arm | 16 B | 256 B | 4 KB | 1 MB |
|---|---|---|---|---|---|
| **ASCII** | std | 4.85 ns | 11.4 ns | 111 ns | 34.4 µs |
| | simd | 4.91 ns | 6.51 ns | 43.4 ns | 20.8 µs |
| | **speedup** | 1.0× | **1.8×** | **2.5×** | **1.7×** |
| **CJK** | std | 8.69 ns | 133 ns | 1.96 µs | 509 µs |
| | simd | 9.44 ns | 23.2 ns | 256 ns | 68.1 µs |
| | **speedup** | 0.9× | **5.7×** | **7.7×** | **7.5×** |
| **emoji** | std | 9.69 ns | 109 ns | 1.57 µs | 396 µs |
| | simd | 13.2 ns | 20.3 ns | 252 ns | 68.7 µs |
| | **speedup** | 0.7× | **5.4×** | **6.2×** | **5.8×** |
| **mixed** | std | 4.34 ns | 144 ns | 2.09 µs | 536 µs |
| | simd | 4.31 ns | 20.2 ns | 252 ns | 69.1 µs |
| | **speedup** | 1.0× | **7.1×** | **8.3×** | **7.8×** |

"mixed" is JSON-shaped text (mostly ASCII syntax, multi-byte values every
few dozen bytes) — the case most real workloads resemble.

Reading the table:

- **Small inputs (16 B)**: a tie within noise (0.7–1.0×). The threshold
  routes them to std, so `from_utf8` ≈ `String::from_utf8`; the sub-1.0
  cells are measurement noise, not a SIMD regression.
- **Medium/large multi-byte-dense (CJK, emoji, mixed)**: the SIMD win is
  **5–8×** and flat from 256 B upward. This is the crate's core value.
- **Pure ASCII**: on this AVX2 CPU the SIMD path also wins, by
  1.7–2.5×. On an SSE2-only CPU the std SWAR ASCII fast path is
  competitive and the SIMD path may lose — measure on your own hardware.
  Callers that need std-equivalent ASCII performance can use
  `from_utf8_std` or `from_utf8_with_threshold(bytes, usize::MAX)`.

These are single-machine medians on a *virtualized* host: repeated runs
of the same rows disagree by up to ~20%, so treat the ratios as
indicative and trust the direction, not the last digit. The numbers in
this table come from one uninterrupted `cargo bench --bench from_utf8`
run.

### The threshold, measured

`MIN_SIMD_LEN` (64 B) is the crossover, and it is worth checking rather
than assuming (`short_inputs` group, std/simd, same run):

| content | 4 B | 8 B | 16 B | 32 B | 48 B | 64 B | 128 B |
|---|---|---|---|---|---|---|---|
| ASCII | 0.84× | 0.88× | 0.85× | 0.89× | 0.94× | 0.98× | 1.00× |
| CJK | 0.81× | 0.84× | 0.94× | 0.71× | 1.01× | 0.98× | **3.9×** |

Below the threshold std wins (or ties); the first unambiguous SIMD win on
multi-byte data shows up just past it. Note the caveat: this is an
AVX2 machine.

### What an SSE2-only host sees (measured, and why the threshold is not CPU-dependent)

The obvious hardening idea is a CPU-class-aware threshold: keep 64 B on
AVX2/NEON, raise it to a few KB where SSE2-only hosts supposedly lose to
std's SWAR ASCII loop. That idea was tested rather than assumed
(`examples/size_sweep.rs`; simdutf8 picks its kernel at runtime, so a
compile-time SSE2 build is forced with `--no-default-features`):

```bash
RUSTFLAGS="-C target-feature=-sse4.2,-avx,-avx2,-avx512f" \
  cargo run --release --no-default-features --example size_sweep
```

Result: on the SSE2 kernel the two paths are **at parity** across the whole
sweep — ASCII speedups landed in 0.89–1.09× from 16 B to 1 MB, multi-byte
results were 0.69–2.23× with the noise band wider than the effect, and the
only clear win was 1 MB CJK (~2.2×). SSE2 does not lose at small sizes, so
raising the threshold there would buy nothing while making the dispatch
depend on the host CPU. **The threshold is therefore a constant.**

### Why there is no SWAR tier for the 16–64 B band

Two SWAR candidates were built and measured — both are in the repo, both are
correct against std, and neither earns a place in the dispatcher.

**Attempt 1 — ASCII-skip SWAR** (`examples/swar_probe.rs`): classify 8 bytes
at a time with a word-wide ASCII test, step byte-by-byte where a word is not
pure ASCII. On 16–64 B this lands at parity with std (0.89–2.72×, run-to-run
noise wider than the effect) and **loses 20–40% on multi-byte content**. The
reason is structural: std's `run_utf8_validation` already *is* this strategy,
inlined into `from_utf8` with no call boundary.

**Attempt 2 — classification SWAR** (`examples/swar_classify.rs`), the
simdjson-style version: classify every byte (ASCII / continuation / 2-, 3-,
4-byte lead) with word-wide masks, derive the required continuation mask by
shifting the lead masks 1/2/3 byte positions, and enforce the four special
second-byte constraints (E0 ≥ A0, ED ≤ 9F, F0 ≥ 90, F4 ≤ 8F — which inside
the legal 0x80..=0xBF range reduce to bit tests). It is exhaustively verified
against std: all 1-, 2- and 3-byte sequences, every `(b0, b1)` pair crossed
with 12×12 interesting `(b2, b3)` values, and 200k random buffers.

It is also decisively slower where it matters:

| size | content | std | SWAR | SWAR speedup |
|---|---|---|---|---|
| 16 B | ASCII | 3.3 ns | 4.2 ns | 0.78× |
| 32 B | ASCII | 4.0 ns | 4.6 ns | 0.85× |
| 64 B | ASCII | 5.5 ns | 5.8 ns | 0.96× |
| 12 B | multi-byte | 6.5 ns | 28.0 ns | 0.23× |
| 48 B | multi-byte | 24.0 ns | 58.9 ns | 0.41× |
| 60 B | multi-byte | 28.8 ns | 84.6 ns | 0.34× |

With an ASCII fast path bolted on, pure-ASCII words reach parity (0.78–1.30×)
— but multi-byte content stays **2.4–4.3× slower**, because classification
costs ~8 word-operations per 8 bytes (five `haszero` classifications, the
C0/C1/F5–F7 rejections, three shifted masks, five carry masks) while std only
pays per *non-ASCII* byte. Multi-byte text is precisely the case this crate
exists for, so a tier that loses there is not a candidate.

Conclusion: the 16–64 B band stays routed to std. What would change it: AVX-512
VBMI-style table lookup (that is what simdjson actually uses — a nibble lookup
needs a shuffling instruction, not 64-bit arithmetic), which is the AVX-512
track below, not SWAR.

Reproduce both: `cargo run --release --example swar_probe` and
`cargo run --release --example swar_classify`.

### Invalid input: two passes, and where they cost

`from_utf8` pays for **two** validation passes when the input is invalid
(SIMD rejects, then std re-validates to build `FromUtf8Error`, whose
constructor is not public). Both fail early, so early errors are cheap; a
late error is what costs. `from_utf8_simd` (the `simd_only` arm) is a
single pass, so it is **~9× faster** on a 1 MB buffer whose first invalid
byte sits mid-buffer (32.1 µs vs 284 µs for `from_utf8`).

Where the error sits dominates the cost, because the SIMD compat tier and
std both fail early (`error_position` group, 1 MB CJK with `0xFF` planted):

| first bad byte at | `from_utf8` | `from_utf8_simd` | `from_utf8_std` |
|---|---|---|---|
| 1% | 5.85 µs | 0.90 µs | 5.14 µs |
| 50% | 284 µs | 32.1 µs | 253 µs |
| 99% | 570 µs | 69.1 µs | 503 µs |
| last | 579 µs | 67.8 µs | 505 µs |

An early error is almost free even with the double pass; a late error is
what makes `from_utf8_simd` worth using. If your workload is dominated by
invalid input, use `from_utf8_simd`.

Run your own:

```bash
cargo bench
# with the cross-check pass (slower, validates SIMD/std agreement):
cargo bench --features verify-simd
```

## When it is NOT faster

- Inputs below the threshold: use the std path.
- You're already calling `String::from_utf8` on the same data and
  *revalidating* it (e.g. after a serde round-trip): the validator
  isn't the bottleneck; revalidate once at the IO boundary.
- You're using `simd-json` or another crate that already validates
  during parsing: the SIMD validation is redundant.

## Usage

```rust
use simd_string_from_utf8::from_utf8;

let bytes: Vec<u8> = std::fs::read("data.json").unwrap();
let text: String = from_utf8(bytes).unwrap();
// text is the same String you would have gotten from
// String::from_utf8(bytes), just faster on large multi-byte buffers.
```

### Explicit control

```rust
use simd_string_from_utf8::{
    from_utf8_simd, from_utf8_slice, from_utf8_slice_with_threshold, from_utf8_std,
    from_utf8_with_threshold, InvalidUtf8,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes: Vec<u8> = std::fs::read("data.json")?;

    // Force the std path (useful for Miri or differential testing):
    let s = from_utf8_std(bytes.clone())?;

    // Override the threshold for your data:
    let s = from_utf8_with_threshold(bytes.clone(), 256)?;

    // Borrowed input: no allocation on either path, and the same threshold
    // override is available (usize::MAX forces std).
    let s: &str = from_utf8_slice(&bytes)?;
    let s: &str = from_utf8_slice_with_threshold(&bytes, 256)?;

    // SIMD-only path (no std fallback); returns a custom error type carrying
    // the original bytes and position info (valid_up_to, error_len):
    let result: Result<String, InvalidUtf8> = from_utf8_simd(bytes);
    Ok(())
}
```

This block is illustrative rather than doctested, but it is valid Rust: it
compiles as written (the `?` needs a `Result`-returning function, which is
why it is wrapped in `main`).

## Safety

The crate's only `unsafe` is a single call to
`String::from_utf8_unchecked`, immediately after a full validation pass
over the same byte range. This is the same invariant that makes
`String::from_utf8` sound. The differential test suite (targeted
invalid-UTF-8 edge cases, expanded boundary codepoint tables, a randomized
splice-and-mutate property test, and error-field comparison against
`str::Utf8Error`) verifies that the crate's results match
`String::from_utf8` byte-for-byte.

The crate is fuzzable:

```bash
cargo fuzz run from_utf8   # differential fuzz against std
```

## Features

| Feature | Description |
|---|---|
| `std` (default) | Enables **only** CPU-feature *detection*: simdutf8 then picks SSE2 / SSE4.2 / AVX2 at runtime. The crate itself is `#![no_std] + alloc` either way, so this is not "uses std APIs" — it is "can look at the CPU". |
| `force-std` | Disable the SIMD path entirely (Miri-friendly). On no_std targets combine with `--no-default-features`. Enabling it alongside `verify-simd` is a no-op (there is no SIMD path left to verify) and the build emits a warning. |
| `verify-simd` | Re-validate every accepted input with std and cross-check verdicts **and** error fields; panics on disagreement (for testing / downstream integration validation). Off by default. |

## `no_std`: what actually changes, and why the default stays `std`

The crate is `#![no_std]` unconditionally; `alloc` is required for `String`.
The single thing the `std` feature buys is **runtime kernel selection**, and
that turns out to decide whether the crate wins at all:

| build | kernel actually used | measured speedup vs std |
|---|---|---|
| default (`std`) | AVX2 on this host, chosen at runtime | 1.7–2.5× ASCII, 5–8× multi-byte |
| `--no-default-features` | chosen at *compile* time from target features; SSE2 on a generic `x86-64` target | **≈ parity** (0.69–2.23×, mostly ~1.0) |

So flipping the default to `no_std` would take the common case — an ordinary
`x86-64` build — from "5–8× on multi-byte text" to "the same speed as std",
and buy nothing for the minority who can already opt out with one line. **The
default therefore stays `std`**, which is also the ecosystem convention for
optional-std crates.

If you must drop std, you can mostly recover the win by telling the compiler
which CPU you target:

```bash
# runtime detection is gone, so pin the kernel at compile time:
RUSTFLAGS="-C target-feature=+avx2" cargo build --no-default-features
# ... or, for a binary you will only run on the build machine:
RUSTFLAGS="-C target-cpu=native" cargo build --no-default-features
```

On `aarch64` this is a non-issue: simdutf8 selects NEON at compile time
automatically (since Rust 1.61), so no_std builds on Apple Silicon or ARM
servers get the fast kernel without extra flags.

One caveat that bites in practice: Cargo unifies features across the graph. If
*any* crate in your dependency tree enables this crate's `std` feature, it is
on for the whole build — so a transitive dependency can quietly undo a
`default-features = false`. Verify with `cargo tree -e features -i
simd-string-from-utf8` before shipping a no_std target.

## Non-goals

- `no_std` support is partial: the crate is `#![no_std]` + `alloc`, but
  `String` requires `alloc`, and the default `std` feature (runtime CPU
  detection) is std-linked. For no_std targets use
  `--no-default-features` (compile-time-only kernels) — and combine with
  `force-std` on targets without any SIMD. This is CI-verified for
  wasm32 / riscv64gc / aarch64.
- No `Box<str>` / `Arc<str>` / `Cow<'static, str>` variants in 0.1;
  planned for 0.2.
- **No streaming / chunked validation API in 0.1.** A caller feeding a
  socket must materialize the buffer today. Adding `from_utf8_chunks`
  means specifying carry-over semantics for a multi-byte character split
  across chunk boundaries (std has no streaming API to mirror), and
  getting that wrong silently rejects valid streams. That is a 0.2 feature,
  with its own differential tests, not a 0.1 promise.
- **No AVX-512 yet, and not by choice.** simdutf8 0.1.5 dispatches
  SSE2/SSE4.2/AVX2 only; its AVX-512 kernel lives on upstream master and
  needs Rust ≥ 1.89, which conflicts with this crate's MSRV 1.81. Note that a
  feature-gated wiring is not possible today even in principle: 0.1.5's
  feature list is `aarch64_neon`, `aarch64_neon_prefetch`, `default`, `hints`,
  `public_imp`, `std` — there is no `avx512` feature to enable. When a
  release ships it: raise MSRV, add an AVX-512 host to CI, and re-measure
  before changing any performance claim here — an AVX-512 kernel can be
  *slower* than AVX2 on some multi-byte mixes, and this README only prints
  numbers it measured. Tracked, not assumed.
- No error position reporting in `from_utf8` (the drop-in function):
  it returns the standard `FromUtf8Error`. Use `from_utf8_simd` to get
  the custom `InvalidUtf8` type which exposes `valid_up_to()` and
  `error_len()` publicly.

## MSRV

1.81 (required for `core::error::Error` in `no_std`).

## License

MIT OR Apache-2.0

[simdutf8]: https://crates.io/crates/simdutf8
