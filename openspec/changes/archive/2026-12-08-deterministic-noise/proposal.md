## Why

`--seed` is documented as reproducible, but on the CPU it currently does nothing: the
initial latent comes from `Tensor::randn(..., &Device::Cpu)`, and the ancestral samplers
add per-step noise from the same unseedable generator. `main.rs` can only warn about it.
That blocks the two things the spec set now makes possible: image-level regression runs
(`etch --cpu --n-steps 2 --seed 7` twice must match) and trustworthy GGUF runs, which
always denoise on the CPU and therefore can never reproduce an image today.

## What Changes

- Every random tensor in both pipelines is produced from the user seed by a host-side
  seeded generator (`StdRng`, ChaCha12) and then copied to the compute device, instead of
  being drawn by the device's global generator.
- The initial latent in FLUX and SDXL derives from the seed.
- Stochastic samplers (`euler-a`, `euler-a-karras`) derive their per-step noise from the
  seed and the step index; `dpm2m-karras` is already deterministic and stays that way.
- `euler-a` moves from the sampling library's `EulerAncestralDiscreteScheduler` to an
  in-tree implementation (`src/schedulers.rs`) with the same math, because the library
  draws noise internally from the device generator and offers no hook.
- `main.rs` stops calling `Device::set_seed` and stops warning that CPU runs are not
  reproducible; `Pipeline::noise_device` is removed because nothing needs it any more.

This is a behavior change: CPU and GGUF runs now honour `--seed`, and two runs with the
same seed on the same backend produce byte-identical images.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `runtime-safety`: the "Seed application and reproducibility" requirement changes from
  "apply the seed to the device, warn on CPU" to "the seed determines every random
  tensor, generated on the host".
- `sdxl-pipeline`: the "Step count and sampler selection" requirement gains the
  determinism guarantee for all three samplers and names the in-tree Euler ancestral
  implementation.

## Impact

- Affected modules: new `src/noise.rs`; `src/schedulers.rs`; `src/flux/run.rs`
  (initial noise + `noise_device` removal); `src/sdxl/run.rs` (initial noise, scheduler
  construction, `noise_device` removal); `src/pipeline.rs` (trait); `src/main.rs` (seed
  block removal); `src/cli.rs` only if a test needs the new seed plumbing.
- Peak memory: noise is generated on the host as F32 then copied to the device. FLUX
  moves 1×16×96×170 ≈ 1.0 MB per image, SDXL 1×4×96×128 ≈ 0.2 MB — negligible beside
  the weights, and it happens once per seed, not per step. No extra model-sized buffers.
- No dependency changes: `rand` is already a dependency.
- No CLI changes: flag names, defaults and bounds stay exactly as pinned by
  `cli_surface_is_pinned`.
- Docs: `AGENTS.md` still claims the CPU RNG cannot be seeded and that `main.rs` seeds
  `noise_device()`; both statements become false and must be replaced.
- Out of scope: bitwise equality of final images across backends (BF16 on GPU vs F32 on
  CPU still differ numerically), cross-build determinism of the host maths, deterministic
  model loading, and seeded behaviour for anything outside a single run.
