## MODIFIED Requirements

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
