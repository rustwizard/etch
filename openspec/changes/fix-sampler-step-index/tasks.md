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

## 3. Review follow-up

- [x] 3.1 Rework the test driver to the production dataflow (scale only the model input,
  step receives the unscaled sample), add nonzero-model-output assertions with the
  numeric terminal value `1−σ` (Karras-Euler `n=2`) and a `scale_model_input` check on
  duplicate timesteps with different sigmas (`n=143`, steps 140/141).
- [x] 3.2 Document `StepScheduler` statefulness, bound-check against `sigmas`, fix the
  AGENTS seed-at-construction wording for DPM and the spec `n=2` scenario wording.
