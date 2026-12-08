## Context

`EmbeddingCache::default_dir()` is constructed unconditionally in
`FluxPipeline::prepare` (`src/flux/run.rs:87`) and inside the text-embedding block of
`SdxlPipeline::prepare` (`src/sdxl/run.rs:140`). Both then call `get` (silent miss /
`Err` + warning) and `set` (temp file + atomic rename). The SDXL path additionally hashes
the LoRA file and four `--local-model` files on every run to build the key.

## Goals / Non-Goals

**Goals**

- Let a run opt out of reading and writing the embedding cache.
- Avoid the key-hashing cost when the cache is not used.
- Keep the default behavior byte-for-byte identical to today.

**Non-Goals**

- TTL, eviction, size limits, a purge command, or an environment variable.
- Deleting entries; `--no-cache` must not mutate the cache directory.

## Decisions

### D1 — A boolean `--no-cache`, not a value-taking flag

The behavior is binary and matches the convention users already know (`--no-cache` on
package managers and compilers). A value-taking `--cache <on|off>` would add parsing and
validation with no use case.

### D2 — Disable by not constructing a cache, not by a flag threaded into the cache type

The pipelines already decide whether to call `get`/`set`; making the cache an
`Option<EmbeddingCache>` keeps `cache.rs` unchanged, keeps the "miss vs error" logic in one
place per pipeline, and makes the disabled path impossible to mistake for a cache miss
(`None` cache ≠ `Ok(None)` lookup).

### D3 — Skip the key hashing when disabled

The SDXL key includes digests of the LoRA file and of four `--local-model` files, which can
be gigabytes. With `--no-cache` those digests exist only to be discarded, so the key is not
built at all: the embedding path runs exactly like a cold-cache miss. This is the main
latency win of the change and the reason `--no-cache` is useful for local models.

### D4 — Log the disabled state once per prepare

`info!("Embedding cache disabled by --no-cache")` (visible with `--verbose`) so a user
debugging "why is this slow" can see the cause without reading the source.

## Risks

- A user may expect `--no-cache` to also remove existing entries; the spec says the
  directory is untouched, and the docs will say so.
- Skipping the digest work also skips the early "file is unreadable" error for LoRA/local
  model files; those files are still opened by the loader, so the failure moves a few
  lines later rather than disappearing.

## Migration

None: the flag is new and off by default.
