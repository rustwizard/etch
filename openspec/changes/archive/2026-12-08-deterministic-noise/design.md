# Design

## Context

`src/flux/run.rs` builds its initial latent with `flux::sampling::get_noise`, which calls
`Tensor::randn(..., device)`. `src/sdxl/run.rs` builds the SDXL latent with `Tensor::randn`
on the compute device and multiplies it by the sampler's initial noise sigma. Two samplers
add per-step noise through `Tensor::randn_like`: the library's
`EulerAncestralDiscreteScheduler` (used for `euler-a`) and our own `KarrasEulerAScheduler`;
`Dpm2mKarrasScheduler` adds none. All three draws go through candle's per-device global
generator; `Device::set_seed` works on Metal/CUDA but returns an error on CPU, so
`main.rs` can only warn when the noise device is the CPU.

## Decisions

### D1: Host-side seeded generator, then copy to the device

Every noise tensor is produced as `Vec<f32>` on the host from `rand::rngs::StdRng`
(ChaCha12, fixed by `rand 0.8`'s documented reproducibility contract), then materialized
with `Tensor::from_slice(..., &Device::Cpu)?.to_device(device)?`.

- Chosen over `Device::set_seed` because the CPU path is the one that matters (GGUF always
  denoises on the CPU) and it cannot be seeded at all.
- Chosen over a device-side PRNG because the aim is the same noise values on every
  backend, not just self-consistent per-backend draws.
- Cost: one host allocation and one H2D copy per tensor. FLUX's latent is 1×16×96×170
  F32 ≈ 1.0 MB; SDXL's is 1×4×96×128 ≈ 0.2 MB; sampler noise has the same shape as the
  live latent. That is once per image (or per step for ancestral samplers), against a DiT
  forward pass measured in tens of seconds — not a memory or time concern.
- Consequence: the guarantee is "same seed + same backend + same dtype + same build".
  Cross-backend equality holds for the noise tensors themselves, not for the final
  images, because BF16 GPU arithmetic and F32 CPU arithmetic diverge.

### D2: Gaussian sampling by Box–Muller in f64, cast to f32

`u1 = 1 - rng.gen::<f64>()` (never 0, so `ln` is finite), `u2 = rng.gen::<f64>()`,
`mag = sqrt(-2 ln u1)`, emit `mag·cos(2πu2)` and `mag·sin(2πu2)`. Two values per pair of
draws keeps the generator stream short and the code dependency-free (`rand_distr` is not a
dependency and adding one needs justification under `openspec/config.yaml` rules).
Values are computed in f64 and cast to f32 once, so the f32 output is stable on a given
platform; libm differences across platforms are out of scope, as stated in the proposal.

### D3: Per-step seeds by splitmix64

A sampler step needs independent noise. The seed for step *i* is
`splitmix64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))`. This is a standard
mixing function: cheap, stateless, and good enough that adjacent steps do not share
structure. It also means the sampler never holds mutable RNG state, so the schedule can be
recreated per image (as `sdxl-pipeline` requires) without losing reproducibility.

### D4: Vendor the Euler ancestral sampler

The library scheduler cannot be seeded, so `src/schedulers.rs` gains `EulerAScheduler`,
a line-for-line transcription of the library's math: scaled-linear betas, alphas-cumprod,
sigmas, leading timestep spacing with `steps_offset = 1`, linear interpolation onto the
timesteps, `init_noise_sigma = max(sigmas)`, and the ancestral step
(`sigma_up/sigma_down` split, derivative, `prev + derivative·dt + noise·sigma_up`).
Reusing the library's sigma construction directly is impossible — the struct fields are
private and the module registers the scheduler behind `build()`.

To keep the transcription honest, a unit test builds the library scheduler with the same
config and compares `timesteps()`, `init_noise_sigma()`, and `scale_model_input()` per
timestep on a fixed tensor. Those three outputs depend on sigmas and timesteps only, so
they verify the schedule without any model weights.

### D5: Keep the library's `Scheduler` trait

`SdxlPrepared::scheduler_type` is dispatched into `Box<dyn Scheduler>`; keeping the
library trait means `EulerAScheduler`, `KarrasEulerAScheduler` and `Dpm2mKarrasScheduler`
remain interchangeable and `generate_sdxl` changes only where schedulers are constructed
(now with the seed).

### D6: Remove `Pipeline::noise_device` and the `set_seed` block

With host-side noise nothing needs to seed a device, and `main.rs`'s `cpu_rng` warning is
now wrong. The trait method is deleted from `pipeline.rs`, both pipeline impls, and
`main.rs`; the `--seed` plumbing (`iter_args.seed = Some(seed)`) is the only channel the
pipelines need.

## Risks / Trade-offs

- [Behavior change for GPU users] GPU runs that relied on `Device::set_seed` now use
  host-generated noise; the same `--seed` will not reproduce images produced by the
  previous version. Accepted: the old seeds were never portable anyway.
- [Bit-for-bit CPU tests] Reproducibility is only testable within one build. Tests assert
  equality of two in-process derivations and of CPU vs CPU tensors; the GPU comparison is
  covered by construction (the same host values) rather than by a GPU test, since CI has
  no GPU.
- [Noise dtype] Noise is generated as F32 and cast to the compute dtype; for BF16 the cast
  rounds, which is exactly what a device-side `randn` in BF16 would have done after
  generation in F32.
