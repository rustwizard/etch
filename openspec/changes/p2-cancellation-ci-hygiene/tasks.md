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
- [x] 4.2 Run fmt, clippy default+metal, `cargo test` (103 unit + 1 integration) and
  `openspec validate --all --strict`.

## 5. Review round 1 follow-up

- [x] 5.1 Trailing checkpoints: `signals::stage` around each fetch/load/tokenize/encode
  (FLUX and SDXL, including `sdxl_clip_emb` between cond/uncond forwards),
  `signals::run_steps` (pre-step + post-last-step), VAE trailing check after the last
  tile, checks after VAE decode and before `save_image` in both pipelines.
- [x] 5.2 Regression tests with injectable probes: stage cancel (before work, during
  work → next stage does not start), run_steps cancel during the last/only step, VAE
  cancel after the last tile.
- [x] 5.3 Ctrl-C hint says "stopping at the next checkpoint"; specs/AGENTS updated;
  new "Interrupt during the last step" scenario.
