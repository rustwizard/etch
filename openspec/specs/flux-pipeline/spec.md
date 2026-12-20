# flux-pipeline Specification

## Purpose

Defines what `etch` does when generating an image with FLUX.1: which model files are
fetched, how resolution, steps and guidance are resolved, how the two text encoders and
the VAE are used, and which device and dtype each stage runs on. Covers the `schnell`,
`dev`, `schnell-gguf` and `dev-gguf` models.

## Requirements

### Requirement: Resolution validation and defaults
FLUX runs SHALL default to height 768 and width 1360 when `--height` / `--width` are
omitted. Both dimensions SHALL be greater than zero and a multiple of 16. VAE tiling
parameters SHALL be validated against the FLUX latent size, which is the image size
divided by 8, before any weights are downloaded or loaded.

#### Scenario: Default resolution
- **WHEN** `etch --model schnell` runs without size flags
- **THEN** the run generates a 768×1360 image

#### Scenario: Misaligned dimensions
- **WHEN** `--height 770` is given
- **THEN** the run aborts with an error stating height must be a multiple of 16, before
  any model files are fetched

#### Scenario: Tiling larger than the latent
- **WHEN** `--vae-tile-size 128` is used with a 768×1360 image, whose latent is 96×170
- **THEN** the run aborts with an error stating the tile size must fit within the latent

### Requirement: Step schedule and guidance per variant
The denoising step count SHALL default to 4 for the `schnell` models and 50 for the
`dev` models, and SHALL be overridable with `--n-steps`. The `schnell` variants SHALL
run without a guidance embedding, because the distilled weights have none, and SHALL
ignore `--flux-guidance`. The `dev` variants SHALL condition on `--flux-guidance`
(default 3.5) and SHALL use the dev shift schedule parameterized by image height.

#### Scenario: Schnell default steps
- **WHEN** `etch --model schnell` runs without `--n-steps`
- **THEN** exactly 4 denoising steps are performed and no guidance tensor is applied

#### Scenario: Dev guidance
- **WHEN** `etch --model dev --flux-guidance 2.0` runs
- **THEN** the dev weights are used with guidance 2.0 and the default 50 steps

### Requirement: Full-precision weight sources
Full-precision FLUX weights SHALL come from `black-forest-labs/FLUX.1-schnell` or
`black-forest-labs/FLUX.1-dev` (`flux1-schnell.safetensors` / `flux1-dev.safetensors`),
with the VAE from `ae.safetensors` in the same repository. An unreadable weight file SHALL
abort the run with an error naming it.

#### Scenario: Cold cache download
- **WHEN** `etch --model schnell` runs with nothing in the HuggingFace cache
- **THEN** `flux1-schnell.safetensors` and `ae.safetensors` are fetched from
  `black-forest-labs/FLUX.1-schnell` and their sizes are logged

#### Scenario: Missing weight file
- **WHEN** a weight file cannot be read
- **THEN** the run aborts before denoising with an error naming that file

### Requirement: GGUF weight sources
GGUF FLUX weights SHALL be fetched from `city96/FLUX.1-schnell-gguf` or
`city96/FLUX.1-dev-gguf` as `flux1-{schnell|dev}-{Q8_0|Q4_K_S}.gguf`, chosen by
`--quantization`. When `--gguf PATH` names a local file, the DiT SHALL load from that path
with no DiT download, while the VAE and text encoders SHALL still come from the Hub.

#### Scenario: Q4 GGUF variant
- **WHEN** `etch --model dev-gguf --quantization q4` runs
- **THEN** `flux1-dev-Q4_K_S.gguf` is fetched from `city96/FLUX.1-dev-gguf` and its size is
  logged

#### Scenario: Local GGUF file
- **WHEN** `etch --model schnell --gguf ./models/flux1-schnell-Q8_0.gguf` runs
- **THEN** the DiT is read from that path with no DiT download, and a missing file aborts
  the run with an error

### Requirement: GGUF device and dtype rules
For any GGUF FLUX model (a `*-gguf` model name or an explicit `--gguf`), the DiT SHALL
run on the CPU with F32 tensors regardless of the selected device or `--dtype`, because
quantized weights dequantize to F32. Text encoding MAY still use the selected accelerator;
its output embeddings SHALL be moved to the DiT device before denoising.

#### Scenario: GGUF on a GPU host
- **WHEN** `etch --model schnell-gguf` runs on a machine with a working GPU backend
- **THEN** the DiT executes on the CPU in F32, and the run completes without a
  device or dtype mismatch error

### Requirement: Text encoding with two encoders
FLUX SHALL encode the prompt with T5-v1.1-XXL (padded or truncated to 256 tokens) and
CLIP ViT-L/14 (exactly 77 positions) and use both embeddings as conditioning. CLIP ids
SHALL be truncated within 77 tokens while preserving a terminal EOS, and padded to 77
with EOS (`pad_with` is None), never token 0. The two encoders SHALL be loaded and run
in parallel by default, and one at a time when `--sequential-te` is given.

#### Scenario: Parallel text encoders
- **WHEN** `etch --model schnell --prompt "a cat"` runs without `--sequential-te`
- **THEN** both encoders are loaded concurrently and both embeddings are used

#### Scenario: Sequential text encoders
- **WHEN** `--sequential-te` is given
- **THEN** T5 finishes loading and encoding before CLIP starts, reducing peak memory at
  the cost of a slower start

#### Scenario: CLIP prompt longer than 77 tokens
- **WHEN** the prompt encodes to more than 77 CLIP tokens
- **THEN** the input is truncated to 77 positions with a terminal EOS and does not fail
  in the position embedding

#### Scenario: Short CLIP prompt
- **WHEN** the prompt encodes to fewer than 77 tokens
- **THEN** the input is padded to 77 positions with EOS

### Requirement: One preparation per run
Weights, text embeddings and seed-independent sampling state SHALL be loaded once per
run and reused for every seed in a batch; per-seed work SHALL be limited to sampling new
noise and denoising. A seed failure SHALL NOT require reloading the model.

#### Scenario: Batch run reuses weights
- **WHEN** `etch --model schnell --seed-range 0-3` runs
- **THEN** the encoders, DiT and VAE are loaded once and four images are produced

### Requirement: Denoising and image output
Denoising SHALL integrate the model prediction over the step schedule and report progress
per step. The latent SHALL be decoded by a VAE that always runs in F32, optionally on the
CPU with `--vae-cpu`, and optionally in overlapping tiles (`--vae-tile-size` /
`--vae-tile-overlap`) blended with feathered weights so borders are not darkened. The
image SHALL be clamped to the displayable range and written to the derived output path,
which SHALL be logged.

#### Scenario: Tiled decode of a large image
- **WHEN** `etch --model schnell --width 2048 --height 1536 --vae-tile-size 128` runs
- **THEN** the VAE decodes overlapping tiles, blends them with feathered weights so no
  border is darkened, writes one image of the requested size, and may show residual
  boundary differences that a larger `--vae-tile-overlap` reduces

#### Scenario: Failure during decode
- **WHEN** the VAE decode or file write fails for one seed
- **THEN** the error is reported, no image is claimed as written, and the run continues
  with the next seed in a batch

### Requirement: Interruptible denoising
The FLUX denoising loop SHALL check for a requested interrupt at each step boundary and
SHALL stop with a cleared progress bar and an "interrupted by user" error instead of
writing a partial image.

#### Scenario: Ctrl-C during denoising
- **WHEN** the user presses Ctrl-C during step 2 of 4
- **THEN** the loop stops after the current step, the progress bar is cleared, and no
  image is saved for that seed
