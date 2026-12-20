# Proposal

## Why

The signed architecture review closed P0 and P1; the remaining P2 items are cheap
reliability and hygiene gaps:

- Ctrl-C is only polled in the denoising loops. `prepare` (text encoder / DiT / UNet /
  VAE loading) and the tiled VAE decode loop ignore the first press, so a long setup or
  tile-by-tile decode cannot be stopped gracefully.
- The GNOME/CI workflow only compiles the CPU feature set; Metal was never compiled by CI.
- `flux::load_gguf` writes directly to stdout (`print!`/`println!`) and bypasses the
  tracing logger (no `RUST_LOG` control, no timestamps with `--verbose`).
- `EmbeddingCache::default_dir` panics via `expect("no home directory")` when `$HOME`
  cannot be determined instead of running without the cache.

## What Changes

- `signals::check(stage)` is called between preparation stages (text-encoder files,
  T5/CLIP load and encode, LoRA load, DiT/UNet load, VAE load) and before every VAE tile
  (`tiled_decode`). A cancelled `prepare` exits with code 130 (no failure record, no
  image); a cancelled tile stops before the next decode. A single synchronous download
  or model forward stays uninterruptible — the second Ctrl-C remains immediate.
- `ci.yml` gains a `metal-check` job on `macos-latest` running
  `cargo check --features metal`; the Linux CPU job stays unchanged.
- GGUF loading messages go through `tracing::info!`; no direct stdout writes.
- `EmbeddingCache::default_dir()` returns `Option<PathBuf>`; without a home directory the
  pipelines log a warning, disable the embedding cache and still generate images.

Out of scope: no CLI changes, no new models, no CUDA CI, no deduplication refactors,
no T5 truncation.

## Impact

`src/signals.rs`, `src/main.rs`, `src/vae_tiling.rs`, `src/flux/run.rs`,
`src/sdxl/run.rs`, `src/flux/gguf.rs`, `src/cache.rs`, `.github/workflows/ci.yml`,
`AGENTS.md`, specs.
