# Proposal

## Why

The architecture review (Architect A + Architect B, signed consensus) found the main
weakness on boundaries: `Option<Prepared>` + `generate(&Args)` leaves lifecycle and
resolved config unchecked; FLUX CLIP receives untruncated ids past its 77-position
limit; per-seed directory/log/image failures do not share one outcome; the JSONL log
does not record effective settings or weight provenance; embedding cache keys cannot
tell that a remote snapshot changed.

## What Changes

- **Typestate pipeline**: `prepare` consumes the unprepared pipeline and returns a
  prepared pipeline; `generate` takes a narrow `GenerateRequest { seed, output }`.
  Tiling/steps/dimensions/scheduler are resolved into the prepared state; the duplicated
  SDXL guidance/LoRA-scale/clip-skip validation in prepare is removed in favour of the
  existing CLI validation.
- **FLUX CLIP**: input ids are truncated to 77 tokens keeping the terminal EOS and
  padded with EOS (`pad_with: None`, never token 0); the FLUX cache key gains a
  per-encoder `clip_encoding` version (old FLUX entries unreachable; SDXL not bumped).
- **Per-seed outcome**: `Generated` / `Failed` / `Interrupted` around directory setup,
  generation and atomic image write. Log I/O errors only warn; atomic image writes
  encode to a temp file in the target directory and rename on success.
- **Run manifest**: schema v2 log entries add `manifest` with effective
  steps/height/width/dtype, canonical model/scheduler/quantization names,
  `etch_version`, `noise_algorithm`, seed source, and weight provenance (Hub snapshot
  revisions or local paths). Historical top-level fields stay.
- **Remote cache identity**: FLUX and default SDXL embedding keys include the resolved
  Hub snapshot revisions of tokenizers, configs and text encoders; local models keep
  their content digests.

Out of scope: no CLI surface change, no common FLUX/SDXL layer, no scheduler math or
seeding changes, no no-clobber policy, no full model downloads in CI.

## Impact

`src/pipeline.rs`, `src/manifest.rs` (new), `src/main.rs`, `src/logger.rs`,
`src/image.rs`, `src/hub.rs`, `src/flux/run.rs`, `src/sdxl/run.rs`, `Cargo.toml`
(`serde` derive). Both pipelines are affected; tests cover the model-free behaviour.
