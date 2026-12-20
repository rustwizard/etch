# Design

## Context

`src/schedulers.rs` implements three SDXL samplers and previously implemented candle's
`Scheduler` trait, whose methods receive the timestep value. Each method resolved the
schedule index with `.position(|t| t == timestep)`, which silently picks the first match
when Karras timesteps repeat (`n_steps=2` gives `[t, t]`).

## Goals / Non-Goals

**Goals:** schedule entries keyed by step index; no out-of-bounds access; full coverage
of every permitted step count in tests.

**Non-Goals:** changing sigma/timestep math or the noise/seed derivation; keeping
API parity with candle's `Scheduler` trait (nothing else uses it).

## Decisions

- Introduce `StepScheduler` in `src/schedulers.rs`: `timesteps()` still exposes the
  conditioning values, while `scale_model_input(sample, step)` and
  `step(model_output, step, sample)` take the step index. `src/sdxl/run.rs` already
  enumerates the timesteps for the loop, so it passes `step` to the samplers and the
  timestep value to the UNet.
- `check_step` bounds-checks the index and returns a candle error.
- Remove `add_noise` from the interface: nothing in the crate called it, and its old
  timestep lookup was a silent first-match; clippy would also flag it as dead code once
  the candle trait impl is gone.

## Risks / Trade-offs

- Schedulers no longer implement candle's `Scheduler` trait; only `src/sdxl/run.rs` and
  the module tests consumed it, and both use `StepScheduler` now.
