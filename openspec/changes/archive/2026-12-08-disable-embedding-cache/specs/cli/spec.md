## MODIFIED Requirements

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
