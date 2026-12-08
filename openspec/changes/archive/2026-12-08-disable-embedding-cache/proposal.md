## Why

The embedding cache is unconditional: every run reads `~/.cache/etch/embeddings/` and
writes entries back. That is the right default, but there is no way to opt out when the
cache is the problem rather than the solution:

- a user who suspects a stale or poisoned entry has to delete files by hand;
- a disk-constrained environment cannot run the model without the cache growing;
- a reproducibility check ("is the image actually the same when embeddings are recomputed
  from scratch?") cannot express "ignore what is on disk" without moving the directory;
- with `--local-model` and `--lora`, building the key hashes gigabytes of weights on every
  run (`file_digest`), which is pure overhead when the user does not want the cache at all.

## What Changes

- Add `--no-cache` (boolean, default off). When set, the run does not read the cache, does
  not write it, and does not compute the file digests that only exist to key the cache.
  Embeddings are computed from the prompt as on a cold cache, and the run logs that the
  cache is disabled.
- Everything else about the cache stays the same, including key composition and the
  atomic-write behavior for runs that do use it.

Not a **BREAKING** change: the flag is new, and its absence keeps today's behavior exactly.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `cli`: `--no-cache` joins the accepted flag inventory.
- `embeddings-cache`: a new requirement states that the cache can be disabled per run and
  what "disabled" covers (read, write and key hashing), with scenarios for a first and a
  second `--no-cache` run.

## Impact

- `src/cli.rs` — one `Args` field and the pinned CLI surface test.
- `src/flux/run.rs` — cache lookup and store become conditional.
- `src/sdxl/run.rs` — the same, plus skipping the LoRA/local-model digests when disabled.
- `AGENTS.md` — CLI table row and a note in the embedding-cache gotcha.
- `openspec/specs/cli/spec.md`, `openspec/specs/embeddings-cache/spec.md`.
- No dependency, default, output-path or spec-format change.
- Memory: unchanged on GPU and CPU-only; the disabled path uses the same tensors as a
  cold-cache run and skips a few file reads.

## Out of scope

- TTL, eviction, size limits or a purge command for the cache.
- An environment variable equivalent; the CLI flag is the contract.
- Deleting existing cache entries: `--no-cache` never mutates the cache directory.
