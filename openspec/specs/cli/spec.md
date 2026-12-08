# cli Specification

## Purpose

Defines the `etch` command-line contract: which flags exist with which defaults,
which values are rejected, how seeds and output paths are derived, and which flags
are reported as ignored for the selected model. Downstream scripts rely on these
names, defaults and derived paths, so changing any of them is a breaking change.

## Requirements

### Requirement: Argument surface
Every argument SHALL be a long-form `--flag` with a stable name. Flag names, enumerated
values and defaults are a user-facing contract: renaming or removing a flag, or changing a
default, is a breaking change. The boolean `--no-cache` SHALL disable the text-embedding
cache for the run and SHALL default to off.

#### Scenario: Full flag inventory
- **WHEN** `etch --help` runs
- **THEN** it lists `--prompt`, `--uncond-prompt`, `--height`, `--width`, `--n-steps`,
  `--seed`, `--seed-range`, `--output`, `--model`, `--guidance-scale`, `--cpu`, `--lora`,
  `--lora-scale`, `--local-model`, `--clip-skip`, `--scheduler`, `--gguf`,
  `--quantization`, `--dtype`, `--vae-cpu`, `--flux-guidance`, `--verbose`,
  `--sequential-te`, `--vae-tile-size`, `--vae-tile-overlap` and `--no-cache`

#### Scenario: Enumerated values
- **WHEN** the help output for the enumerated flags is read
- **THEN** `--model` accepts `schnell|dev|schnell-gguf|dev-gguf|araminta` (default
  `schnell`), `--scheduler` accepts `euler-a|euler-a-karras|dpm2m-karras` (default
  `euler-a`), `--quantization` accepts `q8|q4` (default `q8`), and `--dtype` accepts
  `f32|bf16|f16`

#### Scenario: Default invocation
- **WHEN** `etch` runs with no arguments
- **THEN** it selects model `schnell`, prompt "A rusty robot walking on a beach",
  `--guidance-scale 7.5`, `--flux-guidance 3.5`, `--lora-scale 1.0`, `--clip-skip 1`,
  `--quantization q8`, `--scheduler euler-a`, leaves `--height`, `--width` and
  `--n-steps` unset so the pipeline applies its own defaults, and leaves `--no-cache` off

#### Scenario: Unknown enum value
- **WHEN** `etch --model flux2` runs
- **THEN** argument parsing fails with a non-zero exit code before any weights are
  loaded, and the error names the allowed values

### Requirement: Seed selection
The CLI SHALL treat `--seed` and `--seed-range` as mutually exclusive and SHALL derive
the seed list as: an explicit `--seed` produces exactly one image with that seed; a
`--seed-range START-END` produces one image per inclusive integer seed; with neither
flag, exactly one random `u64` seed is generated.

#### Scenario: Both flags given
- **WHEN** `etch --seed 5 --seed-range 0-3` runs
- **THEN** it exits non-zero with "--seed and --seed-range are mutually exclusive"
  before loading weights

#### Scenario: No seed flag
- **WHEN** `etch` runs without `--seed` or `--seed-range`
- **THEN** exactly one image is generated from one randomly chosen seed

### Requirement: Seed range format and bounds
A seed range SHALL be exactly two non-negative decimal integers separated by a single
`-`, with `end` greater than or equal to `start`, and SHALL contain at most 100,000
seeds (`MAX_BATCH_SEEDS`). Invalid syntax, a descending range, or an oversized range
SHALL abort the run before any weights are loaded.

#### Scenario: Inclusive single-seed range
- **WHEN** `--seed-range 7-7` is given
- **THEN** exactly one image is generated, with seed 7

#### Scenario: Oversized range
- **WHEN** `--seed-range 0-18446744073709551615` is given
- **THEN** the run aborts with an error stating the range exceeds the maximum of
  100,000 seeds, and no seed list is materialized

#### Scenario: Malformed range
- **WHEN** `--seed-range 5`, `--seed-range 1-2-3` or `--seed-range 5-3` is given
- **THEN** the run aborts with a message describing the required `START-END` format or
  that the end must be greater than or equal to the start

### Requirement: Step count bounds
`--n-steps`, when provided, SHALL be between 1 and 1000 inclusive and SHALL be
validated before any model weights are loaded.

#### Scenario: Zero steps
- **WHEN** `--n-steps 0` is given
- **THEN** the run aborts with an error stating at least 1 step is required

#### Scenario: Too many steps
- **WHEN** `--n-steps 1001` is given
- **THEN** the run aborts with an error naming the maximum of 1000

### Requirement: Output path derivation
With `--output PATH` the CLI SHALL write one file per seed named `STEM-SEED.EXT` in the
same directory as `PATH`, keeping the extension. Without `--output` it SHALL generate
`out/out-SEED-RANDOM.png`, where `RANDOM` is a random value. Missing parent directories
SHALL be created. The extension SHALL be `png`, `jpg` or `jpeg` (case-insensitive); a
path without an extension is accepted and treated as PNG.

#### Scenario: Batch output naming
- **WHEN** `etch --output out/cat.png --seed-range 0-2` runs
- **THEN** the files `out/cat-0.png`, `out/cat-1.png` and `out/cat-2.png` are created

#### Scenario: Default output path
- **WHEN** `etch` runs with no `--output`
- **THEN** the image is written under `out/` with a name of the form
  `out-<seed>-<random>.png`

#### Scenario: Unsupported extension
- **WHEN** `--output out/a.webp` is given
- **THEN** the run aborts before loading weights with an error stating the extension
  must be png or jpeg

### Requirement: Warnings for flags FLUX ignores
When any FLUX model is selected, a non-fatal warning SHALL be logged for `--lora`,
`--local-model`, a non-empty `--uncond-prompt`, `--guidance-scale` other than 7.5,
`--scheduler` other than `euler-a` and `--clip-skip` other than 1, and for
`--flux-guidance` other than 3.5 on the schnell variants.

#### Scenario: FLUX model with SDXL-only flags
- **WHEN** `etch --model schnell --lora style.safetensors --clip-skip 2` runs
- **THEN** one warning per ignored flag is logged and generation proceeds

#### Scenario: Schnell guidance flag
- **WHEN** `--model schnell --flux-guidance 2.0` is given
- **THEN** a warning explains that schnell is distilled and runs without guidance

#### Scenario: FLUX defaults stay quiet
- **WHEN** `etch --model schnell` runs with otherwise default flags
- **THEN** no ignored-flag warning is logged

### Requirement: Warnings for flags SDXL ignores
When `araminta` is selected, a non-fatal warning SHALL be logged for `--gguf`,
`--flux-guidance` other than 3.5, `--quantization` other than q8, and for a non-empty
`--uncond-prompt` combined with `--guidance-scale` of 1.0 or lower.

#### Scenario: SDXL model with FLUX-only flags
- **WHEN** `etch --model araminta --gguf flux.gguf --flux-guidance 2.0` runs
- **THEN** one warning per ignored flag is logged and generation proceeds

#### Scenario: Negative prompt without guidance
- **WHEN** `--model araminta --uncond-prompt blurry --guidance-scale 1.0` is given
- **THEN** a warning states that classifier-free guidance is disabled and the negative
  prompt has no effect

#### Scenario: SDXL defaults stay quiet
- **WHEN** `etch --model araminta` runs with otherwise default flags
- **THEN** no ignored-flag warning is logged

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

### Requirement: CLI surface pinned by tests
The accepted long flag names, their default values and their enumerated values MUST be asserted by a unit test, so that renaming, removing, adding or re-defaulting a flag without updating the test fails `cargo test` instead of reaching users.

#### Scenario: Renaming an accepted flag fails the test
- **WHEN** an accepted long flag is renamed in `Args`
- **THEN** `cargo test` fails, and the assertion output names both the removed and the newly added flag

#### Scenario: Changing a default fails the test
- **WHEN** the default value of an accepted flag changes
- **THEN** `cargo test` fails, and the assertion output names the flag whose pin no longer matches

#### Scenario: Adding a flag requires an explicit pin update
- **WHEN** a new long flag is added to `Args` without updating the expected surface
- **THEN** `cargo test` fails, treating the unannounced flag addition the same as a removal

#### Scenario: Enum values are pinned with the flag
- **WHEN** a value of an enumerated flag is added, renamed or dropped
- **THEN** `cargo test` fails, and the assertion output names the flag and the value set that differs
