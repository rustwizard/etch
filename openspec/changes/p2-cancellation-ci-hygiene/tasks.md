# Tasks

## 1. Cooperative cancellation

- [x] 1.1 Add `signals::check(stage)` and map a cancelled `prepare` error to exit 130 in
  `main` (no failure log, no image).
- [x] 1.2 Poll between preparation stages in FLUX and SDXL (text encoder files/load/
  encode, LoRA load, DiT/UNet load, VAE load) and before every VAE tile; add an
  injectable test for the tile loop.

## 2. CI

- [x] 2.1 Add a `metal-check` job on `macos-latest` running `cargo check --features metal`;
  update AGENTS.md CI docs.

## 3. Hygiene

- [x] 3.1 Replace GGUF `print!`/`println!` with `tracing::info!`.
- [x] 3.2 Make `EmbeddingCache::default_dir()` return `Option<PathBuf>`; pipelines warn
  and disable the cache without a home directory (unit test for the mapping).

## 4. Docs and verification

- [x] 4.1 Update AGENTS.md (Ctrl-C checkpoints, test count, CI) and the OpenSpec deltas.
- [x] 4.2 Run fmt, clippy default+metal, `cargo test` (100 unit + 1 integration) and
  `openspec validate --all --strict`.
