# Spec Delta — runtime-safety

## MODIFIED Requirements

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

## ADDED Requirements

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
