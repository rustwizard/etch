## Why

The `flux-pipeline` and `sdxl-pipeline` specs promise that tiled VAE decode blends tiles
"without visible seams or darkening" / "with no seam or brightness step", and `AGENTS.md`
sells tiling purely as an OOM mitigation. That overstates what the implementation can do:
each tile is decoded by the VAE without its neighbours' context, so overlap plus feathered
weights prevents darkened borders and blends the transition, but it cannot guarantee that
the decoded content is identical across a tile boundary. Users who hit a visible seam read
the current wording as a bug claim and file it, or assume tiling is free quality-wise.

The code has been honest for a while (the feather blend normalizes weights, and the unit
test only asserts a constant latent stays constant); the specs and the guide are not.

## What Changes

- State in both pipeline specs what tiling actually guarantees: the image is assembled
  from overlapping tiles with feathered blending, tile borders are normalized so they are
  not darkened, and residual differences at the boundaries are possible because each tile
  is decoded without neighbouring context — increasing `--vae-tile-overlap` reduces them.
- Update the `AGENTS.md` tiling gotcha to say the same, so the tradeoff is visible before
  someone reaches for `--vae-tile-size`.
- No behavior change: this is a documentation-only change to specs and the guide.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `flux-pipeline`: the tiled-decode scenario no longer claims "no visible seams"; it states
  the feathered blend and the residual-boundary caveat.
- `sdxl-pipeline`: the same for the SDXL tiled-decode scenario.

## Impact

- `openspec/specs/flux-pipeline/spec.md`, `openspec/specs/sdxl-pipeline/spec.md`,
  `AGENTS.md`.
- No code, test, dependency, flag, default or output-path change.
- Memory: unchanged; this only describes the existing tradeoff.

## Out of scope

- Changing the tiling algorithm (context-aware tiling, seam-free decoding).
- Changing the default `--vae-tile-size` or `--vae-tile-overlap` values.
