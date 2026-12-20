# Design — P1 architecture hardening

## Context

The signed architecture review (PR #49 era) ranked five P1 boundary problems after the
P0 scheduler fix: unchecked pipeline lifecycle/resolved config, FLUX CLIP inputs past
77 positions, inconsistent per-seed errors, a JSONL log with requested instead of
effective settings and no provenance, and embedding cache keys blind to remote snapshot
changes. P0 (`fix-sampler-step-index`) is merged.

## Decisions

- **Typestate over a flag.** `Pipeline::prepare(self: Box<Self>, ...)` returns
  `Box<dyn PreparedPipeline>` whose `generate(&GenerateRequest)` takes only
  `{seed, output}`. `FluxPrepared` / `SdxlPrepared` own all resolved config (tiling,
  dimensions, steps, guidance, scheduler, dtype, embeddings, weights). `Option<Prepared>`
  and `pipeline not prepared` checks are deleted. `PreparedDescription` exposes the
  effective values plus `WeightSource` records so `manifest::RunManifest` is built once
  in `main`. The duplicate SDXL bounds checks in `prepare_sdxl` are removed because
  `cli::validate_args` runs before any weights load; the tests pinning those bounds still
  pass.
- **Atomic images.** `image::save_image` resolves the format from the destination
  extension, encodes into a hidden unique temp file in the same directory, and renames
  over the destination only on success; failure removes the temp file. `rename` keeps the
  existing overwrite semantics. No no-clobber policy is introduced.
- **One per-seed outcome.** `process_seed` covers directory creation, request building
  and generation (which writes the image atomically). `main` maps outcome to logging:
  `Generated` -> best-effort success entry, `Failed` -> best-effort failure entry and
  next seed, `Interrupted` -> exit 130 with no entry. Logging stays in `main` so a log
  I/O failure cannot lose an already saved image; logger errors are warnings now.
- **FLUX CLIP exactly 77.** A pure `clip_input_ids(ids, eos_id, 77)` truncates to 76
  prefix tokens plus the terminal EOS, then pads with EOS (config has `pad_with: None`;
  token 0 is never padding). `clip_encoding=v2` is part of the FLUX key so old entries
  are unreachable; SDXL is not bumped.
- **Manifest schema v2.** The historical top-level fields remain (`model` and `scheduler`
  now use canonical ValueEnum kebab names, `steps` is the effective value). Every entry
  adds `schema_version: 2` and a `manifest` object: `etch_version`, `noise_algorithm`
  (`host-std-rand08-chacha12-v1`), effective steps/height/width/dtype, device, optional
  scheduler/guidance/flux_guidance/quantization, tiling flags, prompt, seed source, and
  `weights` with role/file/repo/revision or local_path. Hub revisions come from hf-hub's
  `snapshots/<commit>/` cache path without extra network calls.
- **Remote cache identity.** Before computing a key, each pipeline resolves tokenizer,
  config and text-encoder paths it already needs (`repo.get` is cache-fast) and appends
  `hub::cache_identity` (snapshot commit, or local path for local inputs, whose content
  digests are already in the key). FLUX also adds `t5_encoding=v1`/`clip_encoding=v2`.
  This makes old remote keys unreachable on the first run after the change (expected
  cold miss) and makes a snapshot update invalidate embeddings.

## Trade-offs

- Cache hits now resolve text-encoder file paths before lookup; on a cold cache this
  downloads files earlier, but the cache key needs their identity. Loading/encoding is
  still skipped on a hit.
- Local models record paths (their content digests are in the cache key when the cache
  is enabled); Hub files record snapshot revisions. Detailed manifest adds a little JSON
  per log line.
- Renaming over an existing file preserves the previous overwrite behaviour.

## Verification

`cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo clippy --features metal --
-D warnings`, `cargo test` (90 unit + 1 integration), `openspec validate --all
--strict`. Model/GPU smoke was not run (needs model downloads and explicit permission).
