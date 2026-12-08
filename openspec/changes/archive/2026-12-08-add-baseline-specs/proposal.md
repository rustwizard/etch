# Proposal

## Why

OpenSpec is wired into this repo (config, skills, workflow) but `openspec/specs/` is
still empty, so the first real change would start against nothing: a delta spec has no
baseline to modify, and `openspec validate` passes vacuously. Today the behavior the
project actually guarantees — the CLI contract, pipeline semantics, cache invalidation
rules, and process-level behavior such as Ctrl-C and atomic log appends — exists only as
prose in `AGENTS.md`, which no change is ever checked against. Recording that behavior as
capability specs first gives every later change a real diff to write against.

## What Changes

- Five new capabilities are documented from the behavior the code has today:
  `cli`, `flux-pipeline`, `sdxl-pipeline`, `embeddings-cache`, `runtime-safety`.
- The specs capture the invariants that are cheapest to break silently: validation
  bounds, cache-key composition, tiled-VAE normalization, atomic JSONL appends, exit
  code 130, and the "ignored flag" warnings.
- No code, flag, default, output-path, log-format or dependency change. No **BREAKING**
  change: every requirement describes what `etch` already does.

Out of scope: new features (video, img2img, a TUI), refactors, performance work, new
dependencies, and fixing behavior we may consider wrong. A requirement in these specs
that we dislike is changed by a separate change that modifies it, so the baseline stays
honest about today.

## Capabilities

### New Capabilities
- `cli`: the argument surface and preflight validation — flags, defaults, enums, mutual
  exclusion, numeric bounds, output path derivation, and warnings for flags the selected
  model ignores.
- `flux-pipeline`: FLUX.1 schnell/dev and their GGUF variants end to end — resolution
  rules, guidance, device/dtype rules for GGUF, text-encoder loading, denoising, VAE
  decode and image saving.
- `sdxl-pipeline`: SDXL (`araminta` and `--local-model`) end to end — defaults,
  schedulers, classifier-free guidance, CLIP skip, LoRA application, denoising, VAE
  decode and image saving.
- `embeddings-cache`: the on-disk text-embedding cache — location, key composition,
  invalidation rules, atomic writes, and how missing versus unreadable entries behave.
- `runtime-safety`: process-level guarantees — device selection, seeding and CPU
  non-reproducibility, Ctrl-C handling, batch sequencing and failure continuation, and
  `log.jsonl` records.

### Modified Capabilities
None. This is the first set of specs in the repository.

## Impact

- **Files**: new `openspec/specs/**` only. No changes under `src/`, no `Cargo.toml`
  change, no new dependencies, no CI workflow change.
- **Peak memory**: unchanged from today, since no code changes. GPU runs keep their
  current peak — FLUX full weights stay mmaped from the HF cache, `--sequential-te`
  bounds text encoding, and `--vae-cpu` / `--vae-tile-size` / GGUF / lazy LoRA merge
  remain the mitigations. CPU-only runs are unchanged as well.
- **Validation**: `openspec validate --all` is the only new check and it stays manual;
  adding it to CI would be a separate change.
