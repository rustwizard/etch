## Context

`main` parses `Args`, calls `cli::validate_n_steps` and `cli::validate_args`, picks the
device, then calls `pipeline.prepare(...)`. `validate_args` today checks the `--output`
extension and the FLUX `--flux-guidance` bound; the SDXL numeric flags are checked only
inside `SdxlPipeline::prepare`, which runs after the local-model hashing block, the text
encoders and the UNet have been loaded.

## Goals / Non-Goals

**Goals**

- Reject invalid SDXL numeric flags before any network or disk work for weights.
- Reject `--guidance-scale inf`, which currently slips through `> 0.0` and poisons the CFG
  combine with non-finite values.
- State the accepted ranges in the specs so the CLI contract is explicit.

**Non-Goals**

- Validating flags a model ignores (they stay warnings).
- Clamping values to a legal range.

## Decisions

### D1 — Validate in `cli::validate_args`, not in `prepare`

`validate_args` is called by `main` before device selection and before `prepare`, so a
failure there costs nothing. It is also where the `--output` extension and
`--flux-guidance` checks already live, so the contract for "flag values that are wrong
regardless of the model's weights" stays in one place.

### D2 — Keep the `prepare`-time checks as invariants

`SdxlPipeline::prepare` keeps its checks with the same bounds. `prepare` is reachable
without `main` (tests, future callers), and a pipeline that silently accepts an
out-of-contract value is worse than a duplicated assertion. The bounds are written once
per layer; the messages name the flag and the range.

### D3 — Bounds: guidance in (0.0, 100.0], lora-scale in [0.0, 1.0], clip-skip in 1–12

- `guidance_scale == 0.0` is rejected: the spec says the scale is positive, and a zero
  scale has no meaningful CFG interpretation.
- `guidance_scale` values in (0.0, 1.0] stay accepted: they disable CFG per the existing
  contract (with a warning about `--uncond-prompt`), so rejecting them would be a
  breaking change for no benefit.
- The upper bound 100.0 matches `--flux-guidance`: beyond it the CFG combine overflows
  the prediction into non-finite values instead of producing an image.
- `--lora-scale` outside 0.0–1.0 already failed in `prepare`; only the location changes.
- `--clip-skip` outside 1–12 already failed in `prepare`; the layer index has no meaning
  outside that range.

### D4 — Reject, do not clamp

Clamping would hide a typo and produce a plausible-looking but unintended image. The FLUX
bound already rejects, and consistency is worth more than rescuing bad invocations.

## Risks

- A user who ran `--guidance-scale 1e400` (parsed as `inf`) before got a broken image
  after a long wait; now they get an immediate error. That is the intent, but it is a
  visible behavior change: the archived spec records it.
- Bound 100.0 is generous but arbitrary; it exists to catch overflow, not to express
  taste, so the error message says "in 0.0–100.0 (typical range 5.0–10.0)".

## Migration

None: no flag, default or output path changes. Valid invocations are unaffected.
