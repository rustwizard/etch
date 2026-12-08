## Why

`--guidance-scale`, `--lora-scale` and `--clip-skip` are checked only inside the SDXL
pipeline's `prepare`, after the text-encoder hashes may already have run and the UNet and
VAE have been loaded. A typo therefore costs minutes and hundreds of megabytes of reads
before the error appears — and one case is worse than late: `--guidance-scale inf` passes
the `> 0.0` check and reaches the CFG combine, where it overflows the prediction into
non-finite values that are saved as a broken image instead of producing an error.

The FLUX equivalent (`--flux-guidance`) is already validated up front in
`cli::validate_args`, with a finite 0.0–100.0 bound. The SDXL flags should behave the
same way for the same reason.

## What Changes

- Validate the three SDXL-only numeric flags in `cli::validate_args`, before any weights
  are downloaded or loaded: `--guidance-scale` finite in (0.0, 100.0], `--lora-scale` in
  0.0–1.0, `--clip-skip` in 1–12. The values are validated only for `araminta`; FLUX
  models keep ignoring the flags (and keep warning about them).
- Keep the existing `prepare`-time checks as a defense-in-depth invariant, with the same
  bounds, so a pipeline cannot run with an out-of-contract value even if validation is
  bypassed.
- Document the bounds in the two affected specs.

This is not a **BREAKING** change for valid invocations: every value that worked before
still works; `inf` and out-of-range values now fail fast instead of late or silently.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `cli`: the "Guidance scale validation per model" requirement now states that the SDXL
  numeric flags are validated during argument parsing (before any download), names the
  bounds, and covers the non-finite case explicitly.
- `sdxl-pipeline`: the "Classifier-free guidance" requirement states that the guidance
  scale must be finite and at most 100.0, which is what makes the CFG combine well-defined.

## Impact

- `src/cli.rs` — three `anyhow::ensure!` checks in `validate_args` plus unit tests.
- `src/sdxl/run.rs` — existing checks extended with the finite and upper bounds.
- `AGENTS.md` — the `--guidance-scale` gotcha gains the accepted range.
- No new dependency, no flag rename, no default change, no output-path change.
- Memory: unchanged on GPU and CPU-only; the change only removes work before an error.

## Out of scope

- Validating flags that a model ignores (`--flux-guidance` on `araminta`,
  `--guidance-scale` on FLUX): they stay warnings, as today.
- Clamping instead of rejecting: an out-of-range value is a user error, not something to
  repair silently.
- Re-validating `--vae-tile-size`/`--vae-tile-overlap` earlier; they are already checked
  before the VAE decode.
