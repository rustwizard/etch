# runtime-safety Specification

## Purpose

Defines the process-level contract of an `etch` run that is independent of which diffusion
model is used: how the compute device and dtype are picked, how seeds relate to
reproducibility, how Ctrl-C is handled, how a batch of seeds proceeds through failures, and
what is written to `log.jsonl`. Scripts and wrappers depend on these exit codes and log
records.

## Requirements

### Requirement: Device selection
The run SHALL use the CPU when `--cpu` is given. Otherwise it SHALL use GPU device 0 of the
backend the binary was built with (Metal or CUDA) and SHALL fall back to the CPU with a log
message when that device cannot be created. A binary build SHALL NOT enable the Metal and
CUDA backends at once.

#### Scenario: Forced CPU
- **WHEN** `etch --cpu` runs on a GPU host
- **THEN** the reported device is the CPU and generation completes on the CPU

#### Scenario: GPU unavailable
- **WHEN** the binary was built with a GPU backend but the device cannot be initialized
- **THEN** the run logs the fallback and continues on the CPU

#### Scenario: Conflicting backends
- **WHEN** the crate is built with both GPU features enabled
- **THEN** the build fails with a compile error and no binary is produced

### Requirement: Compute dtype defaults
Model weights SHALL default to F32 on the CPU and BF16 on a GPU backend, and `--dtype`
SHALL override that choice with `f32`, `bf16` or `f16`. GGUF FLUX models SHALL always use
F32 for the quantized path regardless of `--dtype`, and the VAE SHALL always decode in F32.

#### Scenario: CPU default
- **WHEN** `etch --cpu` runs without `--dtype`
- **THEN** the reported dtype is F32

#### Scenario: Explicit override
- **WHEN** `--dtype f16` is given on a GPU host
- **THEN** weights are loaded in F16 and the VAE still decodes in F32

### Requirement: Seed application and reproducibility
The seed SHALL determine every random tensor a run produces: the initial latent and any
noise added by a stochastic sampler. Random values SHALL be generated on the host from the
seed and, for sampler noise, from the seed plus the step index, then moved to the compute
device, so the device random number generator is never used. Noise SHALL be identical for a
given seed regardless of backend; same seed, backend and dtype SHALL reproduce images.

#### Scenario: GPU reproducibility
- **WHEN** the same prompt and seed run twice on a GPU backend with non-GGUF weights
- **THEN** both runs produce identical images

#### Scenario: CPU or GGUF run
- **WHEN** the same prompt and seed run twice with `--cpu`, including `schnell-gguf` and
  `dev-gguf` runs
- **THEN** both runs produce identical images, with no warning about an unseedable device
  generator

#### Scenario: Same seed, different backends
- **WHEN** the same seed is used on the CPU and on a GPU backend
- **THEN** the noise tensors are identical and only arithmetic precision differs

#### Scenario: Different seeds
- **WHEN** two runs use different seeds
- **THEN** the initial latent and the sampler noise differ

### Requirement: Graceful interrupt
The first Ctrl-C SHALL request a graceful stop; handler installation SHOULD succeed or
log a warning. Denoising loops, preparation stages (between text-encoder, LoRA, DiT/UNet
and VAE work) and every VAE tile SHALL observe it at the next checkpoint and exit with
code 130, without a failure log entry or partial image. A second Ctrl-C SHALL exit
immediately. One synchronous download or model forward is not interrupted by the first
press.

#### Scenario: First interrupt during a batch
- **WHEN** the user presses Ctrl-C once while a four-seed batch is running
- **THEN** the run stops at the next boundary, prints the force-quit hint, exits with code
  130, and logs no failure entry for the interrupted seed

#### Scenario: Second interrupt
- **WHEN** the user presses Ctrl-C twice
- **THEN** the process exits immediately with code 130 without waiting for the current step
  or VAE decode

#### Scenario: Interrupt during preparation
- **WHEN** the user presses Ctrl-C once while a text encoder, DiT/UNet or VAE is loading
- **THEN** `prepare` returns at the next checkpoint, the run exits with code 130, writes no
  failure log entry and saves no image

#### Scenario: Interrupt between VAE tiles
- **WHEN** the user presses Ctrl-C once after some tiles of a tiled VAE decode finished
- **THEN** the decoder stops before decoding the next tile, exits with code 130 and saves
  no partial image

#### Scenario: Interrupt during the last step
- **WHEN** Ctrl-C is pressed during the final denoising step, the last/only VAE tile, or a
  non-tiled VAE decode
- **THEN** the trailing checkpoint after that work still exits with code 130, saves no
  image and writes no success or failure log entry

#### Scenario: Single synchronous operation
- **WHEN** Ctrl-C is pressed during a synchronous download or one model forward
- **THEN** that operation is not interrupted; the stop happens at the next checkpoint, or
  immediately on a second press

### Requirement: Batch sequencing and failure continuation
A run SHALL load model weights once and process seeds in order, with one outcome per
seed: generated, failed, or interrupted. Non-interrupt failures in directory setup,
generation or image saving SHALL log the error, attempt a failure record, and continue
with the next seed. A log write failure SHALL only warn and SHALL NOT undo a saved image
or abort the batch. A model preparation failure SHALL be fatal before any image exists.

#### Scenario: One seed fails
- **WHEN** the second of three seeds fails during generation
- **THEN** a failure record is written for that seed, and the third seed is still processed

#### Scenario: Model preparation fails
- **WHEN** a required weight file is missing or unreadable
- **THEN** the run exits non-zero before generating any image

#### Scenario: Output directory cannot be created
- **WHEN** creating the output directory for one seed fails
- **THEN** that seed fails without aborting the batch and the remaining seeds run

#### Scenario: Success log cannot be written
- **WHEN** an image is saved but appending its success record fails
- **THEN** a warning is logged, the saved image is kept, and the batch continues

### Requirement: Run log records
Each successful seed SHALL append one JSON object to `log.jsonl` next to the output
image: output path, seed, prompt, canonical model name, effective steps, status `ok`,
and elapsed seconds. A failed seed SHALL append a record with status `failed` and the
error instead of elapsed time. SDXL records SHALL also carry the canonical scheduler,
guidance scale, and `uncond_prompt` when it is not empty. Every record SHALL include
`schema_version: 2` and the resolved `manifest`.

#### Scenario: Successful record
- **WHEN** a schnell run generates an image in `out/`
- **THEN** `out/log.jsonl` gains a line with `status: "ok"`, the seed, the file path,
  `elapsed_secs`, `schema_version: 2` and a `manifest`

#### Scenario: Failed record
- **WHEN** generation fails for a seed
- **THEN** `out/log.jsonl` gains a line with `status: "failed"` and an `error` string, and
  no `elapsed_secs` field

#### Scenario: SDXL extras
- **WHEN** an `araminta` run finishes with `--uncond-prompt blurry`
- **THEN** its log line includes `scheduler`, `guidance_scale` and `uncond_prompt`

#### Scenario: Default steps are resolved in the log
- **WHEN** a schnell run uses the default step count
- **THEN** the log line's `steps` and `manifest.steps` are both 4, not null

### Requirement: Atomic log appends
Each log record SHALL be formatted completely and appended with a single write on a file
opened in append mode, so records from concurrent runs cannot interleave within a line.

#### Scenario: Concurrent runs share a directory
- **WHEN** two `etch` processes write to the same `out/log.jsonl` at the same time
- **THEN** every line is a complete JSON object, with no interleaved fragments

### Requirement: Diagnostic logging
The run SHALL log at info level by default without timestamps or module targets, SHALL
include timestamps and targets when `--verbose` is given, and SHALL honor a `RUST_LOG`
environment filter when it is set.

#### Scenario: Verbose mode
- **WHEN** `etch --verbose` runs
- **THEN** log lines carry timestamps and module targets

#### Scenario: Environment filter
- **WHEN** `RUST_LOG=warn` is set
- **THEN** info-level progress messages are suppressed

#### Scenario: GGUF loader messages
- **WHEN** a GGUF file is loaded
- **THEN** the "Loading GGUF" / "GGUF loaded" messages are emitted through `tracing` at
  info level, follow `RUST_LOG`, and are not written directly to stdout

### Requirement: Output image files
Generated images SHALL be written as three-channel 8-bit files whose format follows the
output path extension: PNG (with fast compression) or JPEG. Unsupported extensions SHALL
be rejected during argument validation rather than after generation. Encoding SHALL
write a unique temporary file in the destination directory and rename it over the
destination only after a complete encode; a failed encode SHALL leave the previous
destination (if any) intact and remove the temporary file.

#### Scenario: JPEG output
- **WHEN** `--output out/a.jpg` is given
- **THEN** a valid JPEG file is written at `out/a-<seed>.jpg`

#### Scenario: PNG output
- **WHEN** `--output out/a.png` is given
- **THEN** a PNG file readable by standard image tools is written at `out/a-<seed>.png`

#### Scenario: Failed encode leaves no partial image
- **WHEN** encoding fails after the destination path was chosen
- **THEN** no truncated file is created at the final path and no temporary file stays

### Requirement: Resolved run manifest
A log entry SHALL carry a `manifest` object resolved once per run: `etch_version`,
`noise_algorithm`, canonical model name, effective steps/height/width/dtype, scheduler,
guidance, quantization, LoRA scale and clip skip when applicable, VAE tiling and
offload settings, seed source, prompt and weight provenance. Provenance SHALL name Hub
repositories with the resolved snapshot revision, or a local path for local inputs.
The same resolved run SHALL produce the same manifest.

#### Scenario: Canonical model name
- **WHEN** a `dev-gguf` run logs a record
- **THEN** the model is `dev-gguf` (not `devgguf`)

#### Scenario: Canonical scheduler name
- **WHEN** an `araminta` run with `--scheduler dpm2m-karras` logs a record
- **THEN** the scheduler is `dpm2m-karras` (not `dpm2mkarras`)

#### Scenario: Provenance records revisions
- **WHEN** a weight file is loaded from the HuggingFace cache
- **THEN** its manifest entry carries the repository and snapshot commit sha

#### Scenario: Manifest is stable
- **WHEN** the same resolved run is repeated with the same inputs
- **THEN** its manifest is identical

#### Scenario: Noise algorithm is recorded
- **WHEN** any image is generated
- **THEN** `manifest.noise_algorithm` names the versioned host noise generator

#### Scenario: SDXL LoRA provenance and effective fields
- **WHEN** an `araminta` run uses `--lora adapter.safetensors --lora-scale 0.5 --clip-skip 2`
- **THEN** the manifest includes a weight entry for the LoRA with its local path,
  `lora_scale: 0.5` and `clip_skip: 2`, and changing any of them changes the manifest

#### Scenario: Local GGUF has no effective quantization flag
- **WHEN** a `dev-gguf` run loads a local `--gguf` file with the default `--quantization q8`
- **THEN** the manifest omits `quantization`, because the local file ignores the flag;
  only a Hub GGUF run records the resolved `q8`/`q4`
