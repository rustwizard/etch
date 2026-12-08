## MODIFIED Requirements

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
