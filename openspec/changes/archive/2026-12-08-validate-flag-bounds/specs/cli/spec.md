## MODIFIED Requirements

### Requirement: Guidance scale validation per model
`--flux-guidance` SHALL be validated only for `dev` and `dev-gguf`: finite, within
0.0–100.0. `--guidance-scale`, `--lora-scale` and `--clip-skip` SHALL be validated only
for `araminta`, during argument parsing and before any weights are downloaded or loaded:
guidance finite in (0.0, 100.0], lora scale in 0.0–1.0, clip skip in 1–12. A flag a model
does not consume SHALL NOT be constrained by it.

#### Scenario: Non-finite guidance for dev
- **WHEN** `--model dev --flux-guidance inf` is given
- **THEN** the run aborts with an error stating the value must be a finite number in
  0.0–100.0

#### Scenario: Same flag on schnell
- **WHEN** `--model schnell --flux-guidance NaN` is given
- **THEN** validation passes, because schnell ignores `--flux-guidance`

#### Scenario: Non-finite SDXL guidance
- **WHEN** `etch --model araminta --guidance-scale inf` runs
- **THEN** the run aborts before downloading or loading any weights, stating that the
  scale must be a finite number in 0.0–100.0

#### Scenario: Out-of-range SDXL flags
- **WHEN** `--model araminta --guidance-scale 100.1`, `--lora-scale 1.5` or
  `--clip-skip 13` is given
- **THEN** each run aborts before loading weights with an error naming the flag and its
  accepted range

#### Scenario: SDXL defaults stay accepted
- **WHEN** `etch --model araminta` runs with otherwise default flags
- **THEN** validation passes and nothing is rejected

#### Scenario: Boundary values
- **WHEN** `--model araminta --guidance-scale 100.0 --lora-scale 0.0 --clip-skip 1` is
  given
- **THEN** validation passes
