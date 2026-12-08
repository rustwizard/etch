# Design

## Context

See `proposal.md` — Why. Constraints that shape the approach:

- `openspec/specs/` is empty and `openspec/changes/archive/` holds nothing yet, so this is
  the first spec set in the repo and every later change will modify or extend it.
- No module under `src/` is touched by this change. It documents behavior implemented by
  `src/cli.rs`, `src/main.rs`, `src/pipeline.rs`, `src/device.rs`, `src/signals.rs`,
  `src/logger.rs`, `src/cache.rs`, `src/vae_tiling.rs`, `src/schedulers.rs`,
  `src/safetensors_stream.rs`, `src/lora.rs`, `src/flux/*` and `src/sdxl/*`. Both pipelines
  are covered; neither is changed.
- The behavior already exists and ships; the specs are a baseline, not a plan.
- Existing unit tests (`cargo test`, 60 tests) already pin several of these claims:
  CLI validation and warnings, seed-range bounds, output extension checks, VAE tiling
  normalization, cache keys and corrupt-entry recovery, LoRA planning, and the noise
  patchify layout. The specs are written so those tests are the natural anchor for each
  scenario they cover.
- CI runs without GPU features, and full model runs are too expensive for CI, so most
  pipeline scenarios stay manual checks.

## Goals / Non-Goals

**Goals:**

- Give each durable behavior a home spec so the next change modifies an existing
  requirement instead of inventing one.
- Keep requirements at the level of observable behavior, so an internal refactor does not
  force a spec edit.
- Make the cheap-to-break invariants explicit: cache key inputs, atomic log appends, tiling
  normalization, exit code 130, validation bounds, ignored-flag warnings.

**Non-Goals:**

- No code, flag, default, path, log-format or dependency change (see proposal).
- Not a restatement of `AGENTS.md`: that file stays the architecture and gotcha guide, the
  specs are the normative behavior contract.
- No new CI job, no new test suite, no benchmark, no performance targets.

## Decisions

### Five capabilities instead of one spec or one spec per module

`cli`, `flux-pipeline`, `sdxl-pipeline`, `embeddings-cache`, `runtime-safety`.

Requirements group by contract surface, not by source file. A single `etch/spec.md` would
make every change touch everything (every delta would rewrite unrelated requirements and
conflict with concurrent changes). One spec per `src/` module would mirror the code, so any
file-level refactor would look like a behavior change. The five-way split keeps each
capability cohesive and small enough that a delta reads as a focused diff.

Placement rule for future requirements: if it differs per model, it belongs to that
pipeline's spec; if it holds for every model, `runtime-safety`; if it is about a flag name,
default, validation bound or derived path, `cli`; if it is about what lands on disk for
embedding reuse, `embeddings-cache`.

Alternative considered: a `flux`/`sdxl`/`core` three-way split. Rejected because the
cache is used by both pipelines and its invalidation rules are the most fragile part of the
system, so it needs its own owner.

### A baseline, including the warts

Every requirement describes what the binary does today — including behavior we might
dislike, such as the GGUF DiT being pinned to CPU/F32, `SRC-1` style flag warnings for flags
a model ignores, the `out/out-{seed}-{rand}.png` default, and CPU runs being
non-reproducible. Writing aspirational requirements would make the first delta a lie and
`openspec archive` would silently lock in behavior that was never implemented. Behavior we
want to change gets a later change with `MODIFIED` requirements, which also makes the
change reviewable on its own.

### Behavior-level wording, no internals

Requirements name flags, files, exit codes, log fields and observable outcomes; they do not
name Rust types, `candle` APIs, threads or data structures. Examples of deliberate
omissions: the exact wording of log messages, the internal `prepare`/`generate` split, the
safetensors read strategy, and performance numbers ("10–30 s VAE decode"). Those drift
without changing behavior, and pinning them would tax every future change.

### Verification stays with the existing tests

Scenarios are phrased so an existing or cheap unit test can cover the ones that matter —
validation bounds, cache-key invalidation, tiling seams, log record shape — while
model-dependent scenarios are described as manual runs (`--cpu --n-steps 1` smoke test).
No new test target, no model downloads in CI.

## Risks / Trade-offs

- **Two sources of truth (`AGENTS.md` vs specs)** → `AGENTS.md` keeps architecture and
  gotchas; specs are normative for behavior. Tasks include a one-line pointer in
  `AGENTS.md` telling contributors to change the spec first, and the OpenSpec workflow
  already regenerates skills rather than hand-editing them.
- **Over-specification** (requirements that force spec edits for pure refactors) →
  behavior-level wording; a delta is reviewed for "would a user notice?" before it is
  written.
- **Under-specification** (an invariant silently missing, so a regression has no spec to
  violate) → the cheap-to-break invariants each got an explicit requirement: cache key
  inputs, atomic appends, tiling normalization, corrupted-entry recovery, exit code 130.
- **This change is pure documentation, so it validates vacuously** → `openspec validate
  --strict` passes, but the value is only proven by the first change that modifies these
  specs; tasks therefore include a dry run of `openspec show --type spec` after archiving.
- **Archive moves files, so a mistake is fatal to the baseline** → archive is the last
  step, preceded by `openspec validate --strict`; rollback is a `git revert` of a
  docs-only commit.

## Migration Plan

1. Review the five spec deltas against the code (reviewer checklist in `tasks.md`).
2. `openspec validate add-baseline-specs --strict`.
3. Archive the change so the deltas become `openspec/specs/**` (`openspec archive
   add-baseline-specs --yes`).
4. Confirm `openspec list --specs` shows the five capabilities and `openspec show cli
   --type spec` renders requirements and scenarios.

Rollback: revert the docs-only commit; no runtime artifact depends on it. No user-facing
migration, no cache or log format change, so nothing on disk needs invalidating.

## Open Questions

- Should `openspec validate --all` run in CI? Deferred: it is a one-line step in
  `.github/workflows/ci.yml`, but it belongs to a workflow change, not to the baseline.
- Should CPU seeding be supported by generating noise from an explicit seeded RNG? That
  would change the `runtime-safety` reproducibility requirement, so it needs its own change.
- Should `log.jsonl` records get a schema version field before more fields accumulate?
  Deferrable; the current shape is documented as-is.

## Test anchors

Every scenario that can be anchored to a unit test names its anchor. Anything not listed
here (full denoising, model download, device selection, Ctrl-C, `log.jsonl` shape) is
verified by reading the code and by the documented `--cpu --n-steps 1` smoke run, because
CI does not load weights.

| Capability | Scenario area | Anchor |
|---|---|---|
| `cli` | seed range parsing, bounds, mutual exclusion | `cli::tests::seed_range_parses_inclusive`, `cli::tests::seed_range_rejects_bad_input`, `cli::tests::seed_range_rejects_oversized_batches` |
| `cli` | output path and extension | `cli::tests::output_extension_validation` |
| `cli` | step count bounds | `cli::tests::n_steps_validation` |
| `cli` | dimensions and tiling bounds | `cli::tests::dimension_validation`, `cli::tests::vae_tiling_validation` |
| `cli` | defaults emit no warnings | `cli::tests::flux_defaults_produce_no_warnings`, `cli::tests::sdxl_defaults_produce_no_warnings` |
| `cli` | ignored-flag warnings | `cli::tests::flux_only_flags_warn_on_sdxl`, `cli::tests::sdxl_only_flags_warn_on_flux`, `cli::tests::schnell_warns_on_flux_guidance`, `cli::tests::uncond_prompt_without_cfg_warns` |
| `cli` | guidance validation per model | `cli::tests::flux_guidance_validation` |
| `flux-pipeline` | prepare builds seed-independent sampling state | `flux::run::tests::patchify_matches_state_new` |
| `sdxl-pipeline` | UNet architecture from `unet/config.json` | `sdxl::config::tests::*` |
| `sdxl-pipeline` | LoRA planning, merge math, lazy backend | `lora::tests::*` |
| `sdxl-pipeline` | scheduler math and timesteps | `schedulers::tests::*` |
| `embeddings-cache` | key stability and part collisions | `cache::tests::same_parts_give_stable_key`, `cache::tests::part_count_and_empty_parts_do_not_collide`, `cache::tests::part_splits_do_not_collide` |
| `embeddings-cache` | LoRA content invalidates the key | `cache::tests::changed_lora_content_changes_key` |
| `embeddings-cache` | miss vs corrupt entry, overwrite | `cache::tests::get_distinguishes_miss_from_corrupt_entry`, `cache::tests::get_reports_access_errors_instead_of_miss`, `cache::tests::set_replaces_corrupt_entry`, `cache::tests::set_get_roundtrip` |
| `runtime-safety` | output file formats | `image::tests::saves_valid_png`, `image::tests::saves_valid_jpeg`, `image::tests::rejects_non_rgb` |
| `runtime-safety` | tiled decode normalization | `vae_tiling::tests::constant_latent_stays_constant` |
