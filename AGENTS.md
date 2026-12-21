# AGENTS.md — etch

> Agent-oriented guide for the `etch` codebase. Assumes the reader knows nothing about the project.

## Project overview

`etch` is a single-crate Rust CLI for text-to-image generation using [Candle](https://github.com/huggingface/candle). It supports two independent diffusion pipelines:

- **FLUX.1** (`src/flux/`) — `schnell`, `dev`, `schnell-gguf`, `dev-gguf`
- **SDXL** (`src/sdxl/`) — `araminta` (`John6666/the-araminta-experiment-fv5-sdxl`)

Backends: Metal on Apple Silicon, CUDA on NVIDIA, or CPU fallback. Weights download automatically from HuggingFace Hub on first run and cache in `~/.cache/huggingface/`.

- Package: `etch` v0.1.0
- Rust edition: 2024
- Toolchain: `stable` (pinned in `rust-toolchain.toml`)
- Author: Rust Wizard
- License: MIT + NO CLAUDE License (MITNC-1.0), declared via `license-file = "LICENSE"` in `Cargo.toml`; individual models have their own licenses (FLUX.1-dev is non-commercial)

## Technology stack

Key crates (see `Cargo.toml`):

| Crate | Purpose |
|-------|---------|
| `candle-core`, `candle-nn`, `candle-transformers` 0.11.1 | ML framework and model implementations |
| `hf-hub` 0.4 (tokio feature) | HuggingFace Hub downloads |
| `clap` 4 (derive) | CLI parsing |
| `image` 0.25 (png, jpeg only) | Saving output images |
| `tokenizers` 0.21 | Text tokenization |
| `indicatif` 0.17 | Progress bars |
| `tracing`, `tracing-subscriber` | Logging |
| `anyhow` | Error handling |
| `serde_json` | JSONL run logs |
| `rand` | Seed generation |
| `sha2`, `dirs` | Embedding cache keys and cache dir (`~/.cache/etch/`) |
| `ctrlc` | Graceful Ctrl-C handling (`src/signals.rs`) |

Release profile: `opt-level = 3`, `lto = true`, `codegen-units = 1`.

## Build & run commands

```bash
# macOS (Apple Silicon, Metal)
cargo build --release --features metal

# Linux / WSL2 (NVIDIA, CUDA)
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
cargo build --release --features cuda

# CPU only
cargo build --release
```

Run the binary (the `--` separator is required when using `cargo run`):

```bash
cargo run --release --features metal -- --prompt "a cat" --model schnell

# Or run the built binary directly
./target/release/etch --prompt "a cat" --model schnell
```

Cargo features:

- `metal` — enables `candle-core/metal`, `candle-nn/metal`, `candle-transformers/metal`
- `cuda` — enables `candle-core/cuda`, `candle-nn/cuda`, `candle-transformers/cuda`
- Default features: empty (CPU only)

Build notes:

- WSL2 OOM workaround: `CARGO_BUILD_JOBS=1 cargo build --release --features cuda`
- `metal` and `cuda` are **mutually exclusive**: enabling both fails the build with a `compile_error!` guard in `src/device.rs`.

## Lint & format

```bash
cargo fmt --check
cargo clippy --features metal   # or --features cuda
```

- `src/main.rs` starts with `#![deny(clippy::unwrap_used)]`. Prefer `?` or `.expect("message")` with a descriptive message.
- Toolchain is pinned to `stable` in `rust-toolchain.toml`.
- Run `cargo clippy --features metal` (or `cuda`) locally before pushing GPU-related changes; CI only compiles the Metal feature (`metal-check` job), not CUDA.

## Testing

Unit tests currently cover CLI validation/warnings, Karras schedulers, PNG/JPEG
saving, LoRA merge planning/math/lazy backend (including safetensors parser
validation), and embedding cache keys/reads/writes. Run them with `cargo test`;
103 unit tests pass. The `cli_surface_is_pinned` test pins every accepted long flag with its
defaults and enum values, so renaming a flag or changing a default fails the suite — update
that pin and `openspec/specs/cli/spec.md` together.

`tests/hub_endpoint.rs` is an end-to-end check that the CLI honours `HF_ENDPOINT` and
`HF_TOKEN`: it points the binary at a local HTTP endpoint and asserts the request URL and
`Authorization: Bearer` header plus the contextualized fetch error.

Further tests are documented in `IMPROVEMENTS.md`, including:

- Unit tests for LoRA key conversion and merging in `src/lora.rs`
- Regression tests for tiled VAE normalization and embedding cache keys/writes
- Integration smoke test: run with `--cpu --n-steps 1` to verify pipeline startup;
  because model downloads/loading remain expensive, run this manually or in scheduled
  CI rather than on every PR

When adding tests, use `cargo test` for unit tests and keep model-independent CLI
integration tests separate from the full model smoke test.

## CI / deployment

Two GitHub Actions workflows live in `.github/workflows/`:

1. **`ci.yml`** — runs on push/PR to `master`:
   - `check` job on `ubuntu-latest` (CPU features only): `openspec validate --all --strict`
     (Node 22 via `setup-node`, CLI pinned to 2.3.0), `cargo fmt --check`, `cargo check`,
     `cargo clippy -- -D warnings`, `cargo test`;
   - `metal-check` job on `macos-latest`: `cargo check --features metal`, so the Metal
     feature compiles in CI. CUDA is still not validated in CI.

2. **`mirror.yml`** — mirrors `master` and `v*` tags to `gitverse.ru:rustwizard/etch.git` via SSH deploy key (`secrets.GITVERSE_SSH_KEY`).

There is no release packaging, Docker image, or crates.io publishing workflow. Default branch is `master`.

## Architecture & code organization

Source tree (`src/**/*.rs`):

| File | Responsibility |
|------|----------------|
| `main.rs` | Entry point: parse CLI, init logging, pick device, resolve seeds, dispatch pipeline, log results |
| `cli.rs` | `Args` struct, enums (`Model`, `SamplerType`, `DtypeArg`, `Quantization`), seed-range parsing, output path generation |
| `device.rs` | `pick_device(cpu)` — Metal/CUDA/CPU selection |
| `pipeline.rs` | `Pipeline` trait and `for_model()` dispatch |
| `hub.rs` | HuggingFace Hub fetch helpers + model-size logging |
| `image.rs` | Save a 3-channel tensor to PNG or JPEG |
| `logger.rs` | Append run results to `log.jsonl` |
| `manifest.rs` | Resolved run manifest: effective config, canonical names, weight provenance |
| `lora.rs` | LoRA merge planning (diffusers/ldm kohya formats), shared merge math, lazy UNet VarBuilder backend |
| `noise.rs` | Host-side seeded noise: `randn(seed, dims, device)` and per-step seed derivation |
| `progress.rs` | Shared `indicatif` denoising progress bar |
| `schedulers.rs` | SDXL samplers: Euler ancestral, Karras Euler-A, DPM++ 2M Karras |
| `signals.rs` | Ctrl-C handling: interrupt flag polled at step/seed boundaries |
| `cache.rs` | Text embedding disk cache (avoid reloading T5/CLIP on repeat prompts) |
| `vae_tiling.rs` | Tiled VAE decode for memory-constrained high-res images |
| `flux/mod.rs` | FLUX module exports |
| `flux/run.rs` | FLUX pipeline implementation |
| `flux/gguf.rs` | GGUF quantized `VarBuilder` loader |
| `flux/model.rs` | Enum wrapper around full vs quantized FLUX DiT |
| `sdxl/mod.rs` | SDXL module exports |
| `sdxl/run.rs` | SDXL pipeline implementation |
| `sdxl/clip.rs` | SDXL dual CLIP embedding helper |

### Runtime flow

1. `main.rs` parses `Args`, validates that `--seed` and `--seed-range` are mutually exclusive, and installs the Ctrl-C handler (`signals::install()`).
2. Initializes `tracing_subscriber` (verbose mode shows timestamps + targets; otherwise minimal).
3. Calls `device::pick_device(args.cpu)`.
4. Resolves seed list: explicit `--seed`, parsed `--seed-range START-END`, or a single random `u64`.
5. Chooses dtype: `BF16` on GPU by default, `F32` on CPU by default, or `--dtype` override.
6. Calls `pipeline::for_model(args.model).prepare(&args, &device, dtype)` **once**. `prepare` consumes the unprepared pipeline and returns a prepared pipeline, loading all weights (text encoders, DiT/UNet, VAE) and resolved state. A `prepare` failure is fatal. The returned prepared pipeline yields the effective `PreparedDescription` (steps, dimensions, dtype, weight provenance) used to build `manifest::RunManifest` once for the run.
7. For each seed (one `process_seed` outcome: `Generated` / `Failed` / `Interrupted`):
   - If the interrupt flag is set (Ctrl-C), exits with code 130.
   - Builds per-seed output path via `cli::output_for_seed` and a narrow `GenerateRequest { seed, output }`.
   - `process_seed` creates parent directories, builds the seed's noise on the host (`src/noise.rs`), and calls `prepared.generate(&request)` — this reuses the prepared weights; the denoising loops poll the interrupt flag at step boundaries. The image is encoded to a temp file in the target directory and renamed on success (`src/image.rs`).
   - On success, logs elapsed time and writes a schema-v2 JSONL entry (extra fields: `manifest`, `schema_version`). A log I/O error only logs a warning; the saved image and the batch are unaffected.
   - On failure: interrupted → exit 130 with no failure entry; any other failure (including directory setup) → logs the error, attempts a best-effort failure record, and **continues** to the next seed.

### Pipeline dispatch (`src/pipeline.rs`)

```rust
pub struct GenerateRequest { pub seed: u64, pub output: String }

pub trait Pipeline {
    /// Consume this unprepared pipeline, load all weights once, and return a
    /// prepared pipeline. There is no way to call `generate` beforehand.
    fn prepare(self: Box<Self>, args: &Args, device: &Device, dtype: DType) -> Result<Box<dyn PreparedPipeline>>;
}

pub trait PreparedPipeline {
    /// Produce one image; may be called many times with different requests.
    fn generate(&self, request: &GenerateRequest) -> Result<()>;
    fn description(&self) -> PreparedDescription;
}

pub fn for_model(model: Model) -> Box<dyn Pipeline> {
    match model {
        Model::Schnell | Model::Dev | Model::SchnellGguf | Model::DevGguf => {
            Box::new(crate::flux::FluxPipeline)
        }
        Model::Araminta => Box::new(crate::sdxl::SdxlPipeline),
    }
}
```

The two-phase split lets batch runs (`--seed-range`) load weights once instead of per seed. `GenerateRequest` is only `{seed, output}`; dimensions, tiling, steps, guidance, scheduler, dtype and models live in the prepared state, so per-seed code cannot see a config that disagrees with the loaded weights. There is no `Option<Prepared>` or `pipeline not prepared` runtime check.

### FLUX pipeline (`src/flux/run.rs`)

- Validates `height % 16 == 0` and `width % 16 == 0`.
- Defaults: height 768, width 1360.
- Default steps: 4 for `schnell`, 50 for `dev`.
- Loads T5-XXL (`mcmonkey/google_t5-v1_1-xxl_encoderonly`) and CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) in **parallel threads** via `std::thread::scope`. CLIP input ids are truncated to exactly 77 positions keeping the terminal EOS and padded with EOS (`pad_with: None`, never token 0); the FLUX cache key carries `clip_encoding=v2` so old entries are not reused.
- Full FLUX DiT loads BF16 safetensors; GGUF loads quantized weights from HF `city96` repos or a local `--gguf` path.
- For GGUF, the DiT device is forced to CPU and dtype to F32.
- Guidance tensor is `None` for `schnell` (distilled) and `Some(Tensor::full(flux_guidance))` for `dev`.
- `prepare` loads text embeddings (or reuses the disk cache), DiT, and VAE, and builds the seed-independent sampling tensors (`img_ids`, `txt_ids`) once via `State::new` on a dummy noise-shaped tensor; per-seed work in `generate` is just noise + patchify (no per-seed copies of the embeddings). The DiT stays resident during VAE decode so batch runs reuse it — see the memory gotcha below.
- Latents are cast to F32 before VAE decode (the VAE always runs in F32).
- VAE decode uses F32 and can be offloaded to CPU with `--vae-cpu`.

### SDXL pipeline (`src/sdxl/run.rs`)

- Validates `height % 8 == 0` and `width % 8 == 0`.
- Defaults: height 768, width 1024 (non-standard; SDXL spec is 1024×1024).
- Default steps: 20.
- Model source: `John6666/the-araminta-experiment-fv5-sdxl`, or a local diffusers directory via `--local-model`.
- Schedulers: `euler-a`, `euler-a-karras`, `dpm2m-karras`, all implemented in `src/schedulers.rs` (the library's Euler ancestral scheduler is replaced because its step noise cannot be seeded). The ancestral samplers receive the seed at construction (`EulerAScheduler`, `KarrasEulerAScheduler`); `Dpm2mKarrasScheduler` is deterministic without a seed. All three implement the local `StepScheduler` trait, addressed by **step index** (see gotcha below).
- Loads two text encoders (CLIP-1 ViT-L/14, CLIP-2 ViT-bigG) in **parallel threads** via `std::thread::scope` (use `--sequential-te` to load them one at a time and bound peak memory) and concatenates embeddings along hidden dim to 2048.
- Supports LoRA for UNet and both text encoders (`--lora`, `--lora-scale`).
- Loads the UNet architecture from the model's own `unet/config.json` (diffusers format) for both the plain and LoRA paths; only the VarBuilder differs (`StreamingBackend` vs `LazyLoraBackend`).
- `prepare` loads embeddings (or reuses the disk cache), UNet, and VAE; the UNet stays resident during decode for batch reuse. The scheduler is recreated per `generate` call (`Dpm2mKarrasScheduler` carries mutable per-step state).

### Device selection (`src/device.rs`)

```rust
pub fn pick_device(cpu: bool) -> Device
```

- `--cpu` → `Device::Cpu`
- compiled with `metal` → `Device::new_metal(0)`, fallback to CPU on failure
- compiled with `cuda` → `Device::new_cuda(0)`, fallback to CPU on failure
- otherwise → CPU

`metal` and `cuda` cannot be enabled together — a `compile_error!` guard at the top of `device.rs` rejects the combination at build time.

### Model loading (`src/hub.rs`)

- `fetch(repo_id, repo, filename)` wraps `hf_hub::ApiRepo::get()` and logs an info message. First run downloads; later runs return cached paths from `~/.cache/huggingface/`.
- `client()` builds the Hub client through `ApiBuilder::from_env()` and passes `HF_TOKEN`
  explicitly: `Api::new()` would always talk to `https://huggingface.co` and ignore the
  token environment variable (it only reads the `huggingface-cli` token file).
- Every fetch failure names the repository and file (`failed to fetch '<file>' from '<repo>'`) while keeping the Hub error as the cause, and adds a hint for 401/403 (gated/private repo → `HF_TOKEN` or `huggingface-cli login`) and transport errors (connectivity, proxy, `HF_ENDPOINT`); the classification looks through `ApiError::TooManyRetries`. Do not lose the `repo_id` argument when adding new call sites — it is the only source of the repository name in the message.
- `log_model_size(path, label)` prints file size in MB/GB after each weight file loads.

## CLI overview

Defined in `src/cli.rs` (clap derive). Key flags:

| Flag | Default | Notes |
|------|---------|-------|
| `--prompt` | `"A rusty robot walking on a beach"` | |
| `--uncond-prompt` | `""` | Negative prompt, SDXL only |
| `--height` | 768 (FLUX) / 1024 (SDXL) | |
| `--width` | 1360 (FLUX) / 1024 (SDXL) | |
| `--n-steps` | 4 / 50 / 20 | Per model |
| `--seed` | random | Reproducible on every backend, including CPU and GGUF |
| `--seed-range` | — | `START-END`, e.g. `0-100` |
| `--output` | `out/out-{seed}-{rand}.png` | |
| `--model` | `schnell` | `schnell`, `dev`, `schnell-gguf`, `dev-gguf`, `araminta` |
| `--guidance-scale` | `7.5` | SDXL only |
| `--flux-guidance` | `3.5` | FLUX dev only |
| `--cpu` | — | Force CPU |
| `--lora` | — | SDXL only, `.safetensors` |
| `--lora-scale` | `1.0` | 0.0–1.0 |
| `--local-model` | — | SDXL only, diffusers dir |
| `--clip-skip` | `1` | SDXL only, 1–12 |
| `--scheduler` | `euler-a` | SDXL only |
| `--gguf` | — | Local FLUX GGUF file |
| `--quantization` | `q8` | `q8` / `q4` |
| `--dtype` | GPU: bf16, CPU: f32 | `f32`, `bf16`, `f16`; GGUF ignores this |
| `--vae-cpu` | — | Decode VAE on CPU |
| `--verbose` | — | Verbose logging |
| `--sequential-te` | — | Load text encoders sequentially (FLUX: T5 then CLIP, saves ~9 GB peak VRAM; SDXL: CLIP-1 then CLIP-2) |
| `--vae-tile-size` | `0` (disabled) | Tile size in latent px for tiled VAE decode (0 = disabled). Recommended: 64 (SDXL), 128 (FLUX) |
| `--vae-tile-overlap` | `8` | Overlap between VAE tiles in latent pixels |
| `--no-cache` | — | Skip the text-embedding disk cache for this run (no read, no write) |

## Spec-driven changes (OpenSpec)

The repo uses [OpenSpec](https://github.com/Fission-AI/OpenSpec) 2.x. Current behavior is described in `openspec/specs/`; a planned change lives in `openspec/changes/<name>/` and is merged into the specs when archived.

`openspec/specs/` is the normative behavior contract; this file is the architecture guide. When they disagree, the spec states what the CLI is supposed to do and the stale side is a bug to fix.

Agent skills are generated into `.agents/skills/` (shared by DSH, GigaCode, OpenCode) and `.claude/skills/` (Claude Code). They are tool output — regenerate with `openspec update` after a CLI upgrade, never hand-edit.

Workflow:

1. `/openspec-propose "<idea>"` — writes `proposal.md`, spec deltas, `design.md`, `tasks.md`. Planning only; no code edits.
2. `/openspec-apply-change` — implements the tasks.
3. `/openspec-archive-change` — merges the spec deltas into `openspec/specs/` and moves the change to `openspec/changes/archive/`.

`/openspec-explore` thinks an idea through without writing artifacts, `/openspec-update-change` revises an existing plan, `/openspec-sync-specs` syncs deltas without archiving.

Headless equivalents (scripts, agents without skills): `openspec new change <name>`, `openspec status --change <name> --json`, `openspec instructions <artifact> --change <name>`, `openspec validate`, `openspec list`, `openspec archive <name> --yes`.

Project constraints for artifacts (CI gates, clippy deny, memory budget, CLI-as-contract) live in `openspec/config.yaml` — extend that file instead of repeating rules in prompts. Extra workflows (`new`, `continue`, `ff`, `verify`, `bulk-archive`, `onboard`) are available via `openspec config profile`.

Requires the `openspec` CLI (2.3.0+) on `PATH`; the npm package needs Node 22.20+.

## Development conventions

- `src/main.rs` denies `clippy::unwrap_used`. Use `?` or `.expect("reason")` with a message.
- Use `cargo fmt --check` and `cargo clippy --features metal` before pushing.
- `// SAFETY:` comments explain `unsafe { VarBuilder::from_mmaped_safetensors(...) }` usage; the underlying files are owned by the HF cache or local model directory and are not modified during inference.
- Prefer minimal, focused changes that match the existing style.
- Default branch is `master`.

## Key gotchas

- **Sampler steps are addressed by step index, not by timestep value** — Karras timesteps can repeat (for `n_steps=2` the schedule gives `sigmas=[σ,σ,0]`, `timesteps=[t,t]`), so looking up a schedule entry by timestep value picks the first match and mis-indexes later steps (DPM++ 2M panicked on `sigmas[i-1]`, Karras-Euler skipped the terminal sigma). `StepScheduler::scale_model_input`/`step` take the enumeration step index from the SDXL loop; the timestep value goes only to the UNet as conditioning. Out-of-range indices return an error.
- **Seeding is host-side, not device-side** — `main.rs` no longer calls `Device::set_seed`. `src/noise.rs` derives every random tensor (initial latent and ancestral sampler noise) from the seed with a host `StdRng` and copies it to the compute device, which is what makes `--seed` work on the CPU and on GGUF runs. Do not add a `Tensor::randn(..., device)` call in a pipeline: it would silently ignore `--seed`. The ancestral samplers (`EulerAScheduler`, `KarrasEulerAScheduler`) take the seed at construction and derive per-step seeds with `noise::derive_seed`; `Dpm2mKarrasScheduler` has no seed. Determinism is per backend and dtype: noise values are identical across backends, final images are not (BF16 vs F32).
- **`metal + cuda` is a compile error** — a `compile_error!` guard in `src/device.rs` rejects builds with both GPU features enabled; pick exactly one backend.
- **GGUF models force dtype=F32 and DiT on CPU** — quantized weights dequantize to F32; mixing BF16 tensors with F32 weights fails in matmul. The DiT also runs on CPU to avoid device mismatches and Metal OOM.
- **`--guidance-scale` is SDXL-only and validated up front** — it must be a finite number in (0.0, 100.0] (typical range ~5–10); values at or below 1.0 disable CFG. `--lora-scale`, `--clip-skip` and the FLUX `--flux-guidance` bound are checked in the same place, before any weights are downloaded. FLUX dev uses `--flux-guidance` (default 3.5); `schnell` ignores guidance because it is distilled. These are separate flags with different semantics.
- **SDXL default resolution is 768×1024**, not the SDXL-standard 1024×1024. FLUX defaults to 768×1360.
- **UNet architecture comes from `unet/config.json`** — both UNet load paths (with and without LoRA) parse the diffusers config into `UNet2DConditionModelConfig` via `src/sdxl/config.rs`. Only the VarBuilder differs: `StreamingBackend` (streaming, no LoRA) vs `LazyLoraBackend` (streaming + per-layer lazy merge) with `--lora`. CLIP/VAE configs still come from candle's hardcoded `StableDiffusionConfig::sdxl`.
- **UNet LoRA merge is lazy and streamed** — with `--lora`, the UNet is built via `VarBuilder::from_backend` over `LazyLoraBackend` (`src/lora.rs`): base weights are read one tensor at a time with positional reads (`pread`) straight from the safetensors file onto the target device — deliberately **not** mmaped, because a long-lived full-file mmap keeps every touched page resident in RSS and would defeat the peak-RSS goal. Merged layers are computed on first access as `W + scale * U @ D` in F32 on the CPU and moved to the device. There is no full CPU copy of the UNet, so peak RAM with `--lora` drops by roughly the UNet's size. Text encoders still merge eagerly (`apply_te_lora`) — they are small. Conv-LoRA (4-D weight updates) are not supported: they fail with a shape error naming the tensor.
- **`log.jsonl` appends are atomic** — each entry is formatted into a single string and written with one `write_all` on an append-mode file (`O_APPEND` / `FILE_APPEND_DATA`), so parallel runs cannot interleave lines. Do not switch back to `writeln!` on the raw `File` — its formatting adaptor can split a line across multiple syscalls.
- **Run manifest in the log** — every `log.jsonl` entry has `schema_version: 2` and a `manifest` object built once in `main` from the effective `PreparedDescription`: steps/height/width/dtype actually used, canonical kebab-case model/scheduler names, `etch_version`, `noise_algorithm`, tiling flags, seed source and weight provenance (Hub repo + snapshot revision, or local path). `selected_device` is the device chosen by `pick_device` (per-stage overrides like GGUF's CPU DiT are not folded into it). Optional fields come from the prepared state, not blindly from `Args`: SDXL records `lora_scale`, `clip_skip` and a `lora` weight entry with its local path; `quantization` is set only for Hub GGUF weights actually selected by `--quantization` — a local `--gguf` path ignores that flag, so the field is omitted. Top-level `model`, `steps`, `scheduler`, etc. remain, with canonical names and effective step counts. `RunManifest::build` is the single place that maps `Args`+`PreparedDescription` to log fields; add new effective settings there rather than to individual pipeline logs.
- **Batch mode continues on failure** — if one seed fails, the loop proceeds to the next seed. `process_seed` returns `Generated`/`Failed`/`Interrupted`; directory setup failures are seed failures, success/failure log I/O errors only warn, and image encoding is atomic (temp file + rename).
- **Batch mode keeps weights resident** — `prepare` loads DiT/UNet **and** VAE once; the denoiser stays in memory during VAE decode (tradeoff for fast batch runs). Mitigations on tight memory: `--vae-cpu`, `--vae-tile-size`, GGUF models.
- **Ctrl-C** — first press stops gracefully at the next cooperative checkpoint. `signals::stage` wraps each synchronous fetch, load, tokenize and encode step with a check before and after the work; `signals::run_steps` checks before every denoising step and **after the last one**; VAE tiles are checked before each tile and once after the final tile; both pipelines also check after the VAE decode and immediately before `save_image`. A cancelled `prepare` makes main exit 130 with no failure log and no image; a cancelled generate goes through `SeedOutcome::Interrupted` (exit 130, progress bar cleared, no image). A single synchronous download or model forward is still not interruptible — the second press exits immediately at any point (including load/VAE decode).
- **VAE CPU offload** — `--vae-cpu` avoids Metal pool growth / CUDA OOM from VAE intermediate activations; decode is slower (~10–30s for 1024×1024).
- **Embedding cache** — repeated runs with the same prompt skip T5/CLIP loading by caching embeddings to `~/.cache/etch/embeddings/`. Cache keys are length-prefixed and versioned (`KEY_FORMAT_VERSION` in `src/cache.rs`) so part sequences can never collide. The key includes prompt, model type, compute dtype, per-encoder encoding versions for FLUX (`t5_encoding=v1`, `clip_encoding=v2`), the resolved Hub snapshot revisions of the tokenizers, configs and text encoders (both pipelines; local models use their content digests), and for SDXL also SHA-256 digests of the LoRA file contents (plus scale) and, for `--local-model`, of the four embedding-relevant files (`tokenizer/tokenizer.json`, `tokenizer_2/tokenizer.json`, both `text_encoder*/model.safetensors` — hashing a few GB once per run), clip_skip, and the CFG batch layout (`cfg1`/`cfg2` — embeddings are batch-2 when `--guidance-scale > 1`). Anything that changes embedding shape or dtype **must** be added to the key or cached tensors will collide across configurations. `--no-cache` disables the cache for a run: embeddings are recomputed, nothing is written, and the `--lora`/`--local-model` file digests are skipped because they only exist to key the cache. Cache is saved in safetensors format; writes go to a unique temp file in the same directory followed by an atomic rename, so a crash cannot leave a truncated entry. Reads distinguish a silent miss (`Ok(None)`) from an unreadable/incomplete entry (`Err` with the reason) — the pipelines warn and recompute on `Err`, which also overwrites the bad entry.
- **`--sequential-te`** — loads text encoders sequentially instead of in parallel (applies to both pipelines). In FLUX, peak VRAM during text encoding drops from ~11 GB to ~1.5 GB; in SDXL, only one of CLIP-1/CLIP-2 is resident at a time. Slightly slower startup (~2–4s).
- **Tiled VAE decode** — splits latent into overlapping tiles before VAE decode. Prevents OOM on high-res images (1536×1536+). Adds 10–50% decode overhead depending on resolution. Use `--vae-tile-size 64` (SDXL) or `128` (FLUX). Tiles are blended with feathered weights so borders are not darkened, but each tile is decoded without its neighbours' context: residual boundary differences are possible and shrink with a larger `--vae-tile-overlap`.

## Security considerations

- **Network downloads:** model weights are downloaded from HuggingFace Hub via `hf-hub`. Ensure users trust the configured repos (`black-forest-labs/FLUX.1-schnell`, `black-forest-labs/FLUX.1-dev`, `city96` GGUF variants, `openai/clip-vit-large-patch14`, `mcmonkey/google_t5-v1_1-xxl_encoderonly`, `laion/CLIP-ViT-bigG-14-laion2B-39B-b160k`, `John6666/the-araminta-experiment-fv5-sdxl`). Gated models (e.g., FLUX.1-dev) require a HuggingFace account/token.
- **Local file paths:** `--gguf`, `--lora`, and `--local-model` accept arbitrary filesystem paths. No additional validation is performed beyond opening the files.
- **Memory-mapped weights:** `VarBuilder::from_mmaped_safetensors` is used with `// SAFETY:` comments. The files must not be modified while mapped.
- **`log.jsonl` concurrency:** entries are appended atomically (single `write_all` on an append-mode file), so parallel runs do not corrupt the log. Keep it that way when modifying `logger.rs`.
- **No sandboxing:** the CLI runs diffusion models locally with full CPU/GPU access. Be cautious with untrusted model files (especially custom GGUF or LoRA weights).
- **SSH deploy key:** `.github/workflows/mirror.yml` uses `secrets.GITVERSE_SSH_KEY` to push to Gitverse. Protect this secret and rotate it if exposed.
