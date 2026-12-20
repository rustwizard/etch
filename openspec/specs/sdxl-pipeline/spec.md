# sdxl-pipeline Specification

## Purpose

Defines what `etch` does when generating an image with SDXL: the default resolution and
step count, classifier-free guidance, CLIP skip, the three samplers, LoRA application to
the UNet and both text encoders, local diffusers model directories, and the decode and
save path. Covers the `araminta` model.

## Requirements

### Requirement: Resolution validation and defaults
SDXL runs SHALL default to height 768 and width 1024 when `--height` / `--width` are
omitted. Both dimensions SHALL be greater than zero and a multiple of 8. VAE tiling
parameters SHALL be validated against the latent size, which is the image size divided by
8, before any weights are loaded.

#### Scenario: Default resolution
- **WHEN** `etch --model araminta` runs without size flags
- **THEN** the run generates a 768×1024 image

#### Scenario: Misaligned dimensions
- **WHEN** `--model araminta --width 1000` is given
- **THEN** the run aborts with an error stating width must be a multiple of 8, before any
  weights are fetched

### Requirement: Step count and sampler selection
The denoising step count SHALL default to 20 and SHALL be overridable with `--n-steps`.
The sampler SHALL be selected by `--scheduler`: `euler-a` (Euler ancestral, the default),
`euler-a-karras`, or `dpm2m-karras`. All three SHALL live in `src/schedulers.rs`, SHALL be
deterministic for a given seed, and SHALL recreate their state per image; ancestral noise
SHALL derive from the seed and step index.

#### Scenario: Default sampler
- **WHEN** `etch --model araminta` runs
- **THEN** 20 steps are taken with the Euler ancestral sampler

#### Scenario: Same seed, ancestral sampler
- **WHEN** `etch --model araminta --scheduler euler-a --seed 7` runs twice on the same
  backend
- **THEN** both runs take the same noise draws at every step and produce identical images

#### Scenario: Batch run with a Karras sampler
- **WHEN** `etch --model araminta --scheduler dpm2m-karras --seed-range 0-2` runs
- **THEN** each of the three images starts from a fresh schedule and a fresh scheduler
  state

### Requirement: Classifier-free guidance
`--guidance-scale` SHALL be finite, greater than 0.0 and at most 100.0, and SHALL default
to 7.5. When it is greater than 1.0, the UNet SHALL be evaluated on a batch of the
negative and positive prompts and the two predictions combined as
`uncond + scale × (cond − uncond)`. When it is 1.0 or lower, guidance SHALL be disabled,
the UNet SHALL be evaluated on a single batch, and `--uncond-prompt` SHALL have no effect.

#### Scenario: Guidance enabled
- **WHEN** `etch --model araminta --uncond-prompt blurry --guidance-scale 7.5` runs
- **THEN** both prompts are encoded and the denoiser prediction is combined with scale 7.5

#### Scenario: Guidance disabled
- **WHEN** `etch --model araminta --uncond-prompt blurry --guidance-scale 1.0` runs
- **THEN** only the positive prompt affects the result, and a warning states that
  `--uncond-prompt` has no effect

#### Scenario: Non-positive guidance
- **WHEN** `--guidance-scale 0` is given
- **THEN** the run aborts with an error stating the scale must be positive

#### Scenario: Non-finite guidance
- **WHEN** `--guidance-scale inf` is given
- **THEN** the run aborts with an error stating the scale must be finite and at most 100.0

### Requirement: Text encoding with two encoders and CLIP skip
SDXL SHALL encode the prompt with CLIP ViT-L/14 and CLIP ViT-bigG, concatenate the two
embeddings along the hidden dimension to 2048, and condition the UNet on the result.
`--clip-skip` SHALL select the hidden layer (1 = last, up to 12) and SHALL be rejected
outside 1–12. The two encoders SHALL load and encode in parallel by default and one at a
time when `--sequential-te` is given.

#### Scenario: CLIP skip
- **WHEN** `etch --model araminta --clip-skip 2` runs
- **THEN** embeddings are taken from the penultimate layer of both encoders and the
  combined conditioning has 2048 hidden channels

#### Scenario: CLIP skip out of range
- **WHEN** `--clip-skip 0` or `--clip-skip 13` is given
- **THEN** the run aborts with an error stating the value must be within 1–12

#### Scenario: Sequential text encoders
- **WHEN** `--sequential-te` is given
- **THEN** CLIP-1 finishes before CLIP-2 starts, so only one encoder is resident at a time

### Requirement: Model sources and local directories
SDXL weights SHALL come from `John6666/the-araminta-experiment-fv5-sdxl` by default.
`--local-model DIR` SHALL replace every model-relative file with the same relative path
inside `DIR`: `tokenizer/tokenizer.json`, `tokenizer_2/tokenizer.json`,
`text_encoder/model.safetensors`, `text_encoder_2/model.safetensors`, `unet/config.json`,
`unet/diffusion_pytorch_model.safetensors` and `vae/diffusion_pytorch_model.safetensors`.

#### Scenario: Local diffusers directory
- **WHEN** `etch --model araminta --local-model ./models/araminta` runs
- **THEN** no model files are downloaded and every listed path is read from that
  directory

#### Scenario: Missing file in the local directory
- **WHEN** a required file such as `unet/config.json` is absent from `--local-model`
- **THEN** the run aborts with an error naming the unreadable path, before denoising

### Requirement: UNet architecture from the model config
The UNet SHALL be constructed from the model's own `unet/config.json` in diffusers format,
both with and without LoRA, so a local model with a different UNet layout is built
correctly instead of silently using an SDXL-base layout.

#### Scenario: Non-standard UNet in a local model
- **WHEN** `--local-model` points at a model whose `unet/config.json` differs from SDXL base
- **THEN** the UNet is built from that config and the run proceeds instead of failing on
  a weight shape mismatch

### Requirement: LoRA application
`--lora PATH` SHALL load a LoRA `.safetensors` file and apply it to UNet layers and both
text encoders at `--lora-scale` (default 1.0, valid range 0.0–1.0). A file containing no
keys ending in `.lora_down.weight` SHALL be rejected as an invalid LoRA. UNet base weights
SHALL be streamed tensor by tensor and merged lazily rather than materialized in full on
the CPU. Four-dimensional (convolutional) LoRA updates are not supported and SHALL fail
with an error that names the offending tensor.

#### Scenario: LoRA applied to both UNet and text encoders
- **WHEN** `etch --model araminta --lora style.safetensors --lora-scale 0.8` runs
- **THEN** the text encoders and the UNet both use the adapter at strength 0.8

#### Scenario: Invalid LoRA file
- **WHEN** `--lora` names a safetensors file with no `.lora_down.weight` keys
- **THEN** the run aborts with an error explaining the file does not look like a LoRA

### Requirement: Denoising and image output
SDXL SHALL sample latents of shape 1×4×(height/8)×(width/8) scaled by the sampler's
initial noise sigma, report progress per step, and decode with an F32 VAE after dividing
the latent by the VAE scale factor. Decode MAY run on the CPU (`--vae-cpu`) and MAY be
tiled (`--vae-tile-size` / `--vae-tile-overlap`) with feathered blending so borders are
not darkened. The image SHALL be mapped to the displayable range and written to the
derived output path.

#### Scenario: Tiled decode
- **WHEN** `etch --model araminta --width 1536 --height 1536 --vae-tile-size 64` runs
- **THEN** the latent is decoded in overlapping tiles, blended with feathered weights so no
  border is darkened, and the result may show residual boundary differences that a larger
  overlap reduces

### Requirement: Interruptible denoising
The SDXL denoising loop SHALL check for a requested interrupt at each step boundary and
SHALL stop with a cleared progress bar and an "interrupted by user" error instead of
writing a partial image.

#### Scenario: Ctrl-C during denoising
- **WHEN** the user presses Ctrl-C mid-run
- **THEN** the current step completes, the progress bar is cleared, and no image is saved
  for that seed

### Requirement: Sampler stepping is addressed by step index
The SDXL samplers SHALL address schedule entries by step index (`0..timesteps().len()`),
not by the timestep value, because Karras timesteps can repeat. The timestep value SHALL
only be used as the conditioning input to the UNet.

#### Scenario: Two-step Karras schedule with duplicate timesteps
- **WHEN** `etch --model araminta --scheduler euler-a-karras --n-steps 2` or
  `--scheduler dpm2m-karras --n-steps 2` runs with any seed
- **THEN** both indexed steps are applied without panic: the duplicate timestep values
  `[t, t]` do not collapse the second step onto the first, and the last step applies the
  terminal `σ=0` transition (for Karras-Euler the first step is the σ→σ no-op defined by
  the schedule)

#### Scenario: Any permitted step count
- **WHEN** any sampler runs with any `n_steps` in 1..=1000
- **THEN** the full scale + step loop completes without panic and produces finite latents

#### Scenario: Out-of-range step index
- **WHEN** a sampler method is called with a step index at or past the number of steps
- **THEN** it returns an error instead of indexing out of bounds
