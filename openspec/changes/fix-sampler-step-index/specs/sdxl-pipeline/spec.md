# Spec Delta

## ADDED Requirements

### Requirement: Sampler stepping is addressed by step index
The SDXL samplers SHALL address schedule entries by step index (`0..timesteps().len()`),
not by the timestep value, because Karras timesteps can repeat. The timestep value SHALL
only be used as the conditioning input to the UNet.

#### Scenario: Two-step Karras schedule with duplicate timesteps
- **WHEN** `etch --model araminta --scheduler euler-a-karras --n-steps 2` or
  `--scheduler dpm2m-karras --n-steps 2` runs with any seed
- **THEN** both indexed steps are applied without panic: the duplicate timestep values
  `[t, t]` do not collapse the second step onto the first, and the last step applies the
  terminal `σ=0` transition (for Karras-Euler the first step is the σ→σ no-op defined by
  the schedule)

#### Scenario: Any permitted step count
- **WHEN** any sampler runs with any `n_steps` in 1..=1000
- **THEN** the full scale + step loop completes without panic and produces finite latents

#### Scenario: Out-of-range step index
- **WHEN** a sampler method is called with a step index at or past the number of steps
- **THEN** it returns an error instead of indexing out of bounds
