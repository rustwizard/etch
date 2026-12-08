## MODIFIED Requirements

### Requirement: Step count and sampler selection
The denoising step count SHALL default to 20 and SHALL be overridable with `--n-steps`.
The sampler SHALL be selected by `--scheduler`: `euler-a` (Euler ancestral, the default),
`euler-a-karras`, or `dpm2m-karras`. All three SHALL live in `src/schedulers.rs`, SHALL be
deterministic for a given seed, and SHALL recreate their state per image; ancestral noise
SHALL derive from the seed and step index.

#### Scenario: Default sampler
- **WHEN** `etch --model araminta` runs
- **THEN** 20 steps are taken with the Euler ancestral sampler

#### Scenario: Same seed, ancestral sampler
- **WHEN** `etch --model araminta --scheduler euler-a --seed 7` runs twice on the same
  backend
- **THEN** both runs take the same noise draws at every step and produce identical images

#### Scenario: Batch run with a Karras sampler
- **WHEN** `etch --model araminta --scheduler dpm2m-karras --seed-range 0-2` runs
- **THEN** each of the three images starts from a fresh schedule and a fresh scheduler
  state
