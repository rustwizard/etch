# Proposal

## Why

The SDXL Karras samplers looked up schedule entries by the timestep value, but timestep
values are not unique: for `n_steps=2` the Karras schedule yields `sigmas=[σ,σ,0]` and
`timesteps=[t,t]`. A value lookup always resolves to index 0, so DPM++ 2M indexed
`sigmas[i-1]` with wrapping arithmetic (panic) and Karras-Euler ran a no-op first step and
never applied the terminal sigma. The same pattern affects any step count whose Karras
timesteps collide (859 of 1..=1000).

## What Changes

- The three SDXL schedulers are addressed by **step index** (`0..timesteps().len()`) for
  `scale_model_input` and `step`, instead of looking up a timetable entry by timestep
  value. Timesteps stay the conditioning input to the UNet.
- `add_noise` (previously resolved by timestep value with a silent first-match) is removed
  from the sampler interface; no caller in the crate used it.
- Out-of-range step indices return an error instead of indexing out of bounds.
- Regression tests: `n_steps=2` for both Karras samplers and a full sweep of every
  `n_steps` in `1..=1000` through scale + step.

Out of scope: the sigma/timestep schedule formulas themselves, random seeding, UNet math,
CLI changes.

## Capabilities

### New Capabilities

(none)

### Modified Capabilities

- `sdxl-pipeline`: sampler stepping is addressed by step index; every permitted
  `n_steps` (1..=1000) completes a full denoising loop without panic, including Karras
  schedules with duplicate timesteps.

## Impact

- `src/schedulers.rs`: `StepScheduler` trait replaces the candle `Scheduler` impls;
  `timestep_index` lookup and `add_noise` removed.
- `src/sdxl/run.rs`: the denoising loop passes the enumeration step index to
  `scale_model_input`/`step` and keeps passing the timestep value to the UNet.
- No CLI, output, memory or dependency changes.
