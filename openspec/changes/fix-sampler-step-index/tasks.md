# Tasks

## 1. Fix

- [x] 1.1 Replace the timestep-value lookup in `src/schedulers.rs` with a `StepScheduler`
  trait addressed by step index (bounds-checked) and update `src/sdxl/run.rs` to pass the
  enumeration index; verify `cargo check`.
- [x] 1.2 Add regressions: `n_steps=2` for both Karras samplers, the full `1..=1000`
  scale+step sweep, and out-of-range errors; verify `cargo test schedulers`.

## 2. Docs and verification

- [x] 2.1 Note the index-addressed samplers in `AGENTS.md`.
- [x] 2.2 Verify `cargo fmt --check`, `cargo clippy -- -D warnings`,
  `cargo clippy --features metal -- -D warnings`, `cargo test` and
  `openspec validate --all --strict`.
