# Design — P2 cancellation, CI and hygiene

## Context

P0 (`fix-sampler-step-index`, PR #50) and P1 (`p1-architecture-hardening`, PR #51) are
merged. This change closes the remaining P2 reliability and hygiene items from the
signed architecture consensus.

## Decisions

- **Cooperative `signals::check(stage)`**: returns an error when the first Ctrl-C was
  requested. Polled at preparation stage boundaries in both pipelines: before/after text
  encoder loading and encoding (each encoder), around LoRA loading, before and after
  DiT/UNet construction and VAE loading, and before every VAE tile. `main` maps a
  `prepare` error with `interrupted()` set to exit code 130; a cancelled tile travels
  through the existing `SeedOutcome::Interrupted` boundary. `tiled_decode` delegates to
  `tiled_decode_checked` with an injectable probe so a unit test can cancel after the
  first tile without touching the process-wide flag.
- **Trailing checks (review round 1)**: every synchronous stage is wrapped in
  `signals::stage` (check before and after the work), so downloads are checked one by one
  and a load cancel cannot be followed by tokenize/encode. T5/CLIP loading, tokenization
  and encoding are separate stages; `sdxl_clip_emb` checks after load, between the
  conditional and unconditional forwards and after encoding. The denoising loops use
  `signals::run_steps`, which checks before every step and once after the last step;
  `tiled_decode` checks after the last tile, and both pipelines check after the VAE decode
  and immediately before `save_image`. Without these trailing checks a Ctrl-C during the
  final forward/or decode was lost: the image was saved and the run exited 0.
- **Uninterruptible single operations**: downloads and one model forward stay synchronous;
  the second Ctrl-C exits immediately, as documented in AGENTS.md and the spec.
- **Metal CI job**: add a `metal-check` job (`macos-latest`, `cargo check --features
  metal`) next to the Linux CPU job; `cargo fmt`/clippy/tests stay Linux-only. A fresh
  rust-cache key is used by the standard action.
- **GGUF logging**: replace `print!`/`println!` in `flux::load_gguf` with
  `tracing::info!` ("Loading GGUF" / "GGUF loaded") so `RUST_LOG` and verbose mode apply.
- **Home-less cache**: `EmbeddingCache::default_dir()` returns `Option<PathBuf>`
  (`home_cache_dir(home)` is unit-tested). Call sites in both pipelines log a warning and
  run with `cache = None`; `--no-cache` keeps its existing message.

## Trade-offs

- A single synchronous download/forward can still delay a graceful stop; a second Ctrl-C
  remains the escape hatch.
- `metal-check` adds a macOS runner job (minutes per PR); CUDA still untested.
- Home-less runs lose the embedding cache but no longer panic.

## Verification

`cargo fmt --check`, `cargo clippy -- -D warnings`, clippy/tests with
`--features metal`, `cargo test` (100 unit + 1 integration), `openspec validate --all
--strict`. Model/GPU smoke was not run.
