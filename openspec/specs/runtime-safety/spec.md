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
Installing a Ctrl-C handler SHOULD succeed; if it does not, the run SHALL log a warning and
continue. The first Ctrl-C SHALL request a graceful stop: every denoising loop and the seed
loop SHALL observe it at the next step or seed boundary, print a message telling the user
that a second press forces an exit, and terminate the process with exit code 130 without
writing a failure log entry. A second Ctrl-C SHALL exit immediately with code 130.

#### Scenario: First interrupt during a batch
- **WHEN** the user presses Ctrl-C once while a four-seed batch is running
- **THEN** the run stops at the next boundary, prints the force-quit hint, exits with code
  130, and logs no failure entry for the interrupted seed

#### Scenario: Second interrupt
- **WHEN** the user presses Ctrl-C twice
- **THEN** the process exits immediately with code 130 without waiting for the current step
  or VAE decode

### Requirement: Batch sequencing and failure continuation
A run SHALL load model weights once and then process seeds in order. Before each seed it
SHALL check for an interrupt and exit with code 130 if one was requested. If generation for
a seed fails, the run SHALL log the error, append a failure record to the log, and continue
with the remaining seeds instead of aborting the batch. A failure to prepare the model
SHALL be fatal and abort the run before any image is generated.

#### Scenario: One seed fails
- **WHEN** the second of three seeds fails during generation
- **THEN** a failure record is written for that seed, and the third seed is still processed

#### Scenario: Model preparation fails
- **WHEN** a required weight file is missing or unreadable
- **THEN** the run exits non-zero before generating any image

### Requirement: Run log records
Each successful run of a seed SHALL append one JSON object to `log.jsonl` in the directory
of the output image, containing at least the output file path, seed, prompt, model name in
lowercase, requested step count, status `ok`, and elapsed seconds. A failed seed SHALL
append a record with status `failed` and the error text instead of an elapsed time. SDXL
records SHALL also carry the scheduler and guidance scale, plus the negative prompt when it
is not empty.

#### Scenario: Successful record
- **WHEN** a schnell run generates an image in `out/`
- **THEN** `out/log.jsonl` gains a line with `status: "ok"`, the seed, the file path and
  `elapsed_secs`

#### Scenario: Failed record
- **WHEN** generation fails for a seed
- **THEN** `out/log.jsonl` gains a line with `status: "failed"` and an `error` string, and
  no `elapsed_secs` field

#### Scenario: SDXL extras
- **WHEN** an `araminta` run finishes with `--uncond-prompt blurry`
- **THEN** its log line includes `scheduler`, `guidance_scale` and `uncond_prompt`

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

### Requirement: Output image files
Generated images SHALL be written as three-channel 8-bit files whose format follows the
output path extension: PNG (with fast compression) or JPEG. Unsupported extensions SHALL be
rejected during argument validation rather than after generation.

#### Scenario: JPEG output
- **WHEN** `--output out/a.jpg` is given
- **THEN** a valid JPEG file is written at `out/a-<seed>.jpg`

#### Scenario: PNG output
- **WHEN** `--output out/a.png` is given
- **THEN** a PNG file readable by standard image tools is written at `out/a-<seed>.png`
