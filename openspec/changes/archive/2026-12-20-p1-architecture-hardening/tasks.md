# Tasks

## 1. Typestate and request

- [x] 1.1 `Pipeline::prepare(self: Box<Self>)` returns `Box<dyn PreparedPipeline>`; add
  `GenerateRequest { seed, output }`, `PreparedDescription`, and delete `Option<Prepared>`
  plus the runtime "not prepared" checks.
- [x] 1.2 Move tiling/steps/dimensions/scheduler resolution into prepared state; remove
  the duplicated SDXL bounds checks from `prepare_sdxl` (CLI validation runs first).

## 2. Per-seed reliability and durable output

- [x] 2.1 Add `SeedOutcome` (`Generated`/`Failed`/`Interrupted`) and `process_seed`;
  directory failures become seed failures, log I/O errors warn only, interrupted seeds
  exit 130 without a failure record.
- [x] 2.2 Make `image::save_image` encode to a temp file in the destination directory and
  rename on success; explicit PNG/JPEG format; cleanup on failure.

## 3. FLUX CLIP correctness

- [x] 3.1 Truncate CLIP ids to 77 tokens keeping terminal EOS and pad with EOS; add
  `clip_encoding=v2` to the FLUX cache key only.

## 4. Run manifest and provenance

- [x] 4.1 Add `manifest::RunManifest` (schema v2) and write it in every log entry with
  effective config, canonical ValueEnum names, `etch_version`, `noise_algorithm` and
  weight provenance.
- [x] 4.2 Add Hub snapshot-revision helpers and record provenance for FLUX/SDXL weights,
  tokenizers and configs.

## 5. Cache identity

- [x] 5.1 Include tokenizer/config/text-encoder snapshot revisions in FLUX and default
  SDXL embedding keys (local models keep content digests).

## 6. Docs and verification

- [x] 6.1 Update AGENTS.md (pipeline API, runtime flow, manifest, CLIP, cache keys, test
  count) and the OpenSpec deltas.
- [x] 6.2 Run `cargo fmt --check`, clippy default+metal with `-D warnings`, `cargo test`
  (90 unit + 1 integration) and `openspec validate --all --strict`.

## 7. PR #51 review follow-up

- [x] 7.1 Manifest effective fields from prepared state: SDXL `lora_scale`, `clip_skip`,
  and a LoRA `WeightSource` with its local path; `quantization` comes only from the
  prepared pipeline (Hub GGUF), local `--gguf` omits the ignored flag; `selected_device`
  names the selected device; regression tests for each.
- [x] 7.2 Image temp name is short and independent of the destination basename
  (`NAME_MAX` test at 255 bytes); add failed-rename and missing-directory tests.
- [x] 7.3 Extract `run_batch` and test batch continuation after a failed seed and after
  a log I/O failure.
- [x] 7.4 Isolate cache-key tests: CLIP version at fixed identities, per-artifact Hub
  revisions via production identity helpers, and SDXL parts free of FLUX-only versions.
- [x] 7.5 Fix OpenSpec scenarios: canonical model/scheduler examples split, `uncond_prompt`
  only when non-empty; add LoRA/quantization manifest scenarios.
