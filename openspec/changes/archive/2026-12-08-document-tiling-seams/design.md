## Context

`src/vae_tiling.rs::tiled_decode` already blends tiles with feathered ramps and divides by
the accumulated weight sum (`(x + 1) / (overlap + 1)`), which removes darkened borders —
the unit test `constant_latent_stays_constant` pins exactly that. What the implementation
cannot do is make a tile's decoded content equal to what the full-image decode would have
produced: each tile enters the VAE without its neighbours' context, so boundary content is
approximate. The specs and `AGENTS.md` currently promise "no visible seams", which the code
does not and cannot claim.

## Goals / Non-Goals

**Goals**

- Make the specs state what tiling guarantees and what it does not.
- Make the tradeoff visible in `AGENTS.md` next to the recommendation to use tiling.

**Non-Goals**

- Changing the algorithm, defaults or tests: the code is correct, the wording is not.

## Decisions

### D1 — Keep the guarantee about darkening, drop the guarantee about seams

The feather normalization is a real guarantee (borders are not darkened); seam-free output
is not, because VAE decoding is context-dependent. The specs keep the first and replace
the second with "residual differences are possible and shrink with overlap".

### D2 — Document, do not implement context-aware tiling

Context-aware tiling (decoding tiles with one-tile borders and cropping) would add
memory and latency for a marginal quality gain; it is a separate change if anyone needs it.

## Risks

- None to behavior. Users who relied on the stronger claim get an accurate statement; the
  next step if they see a seam is a larger `--vae-tile-overlap`, which the docs now say.

## Migration

None.
