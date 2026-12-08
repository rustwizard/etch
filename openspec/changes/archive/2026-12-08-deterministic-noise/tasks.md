## 1. Seeded noise module

- [x] 1.1 Add `src/noise.rs` with `randn(seed, dims, device)` (host `StdRng` + Box–Muller, f64 → f32, CPU tensor copied to the device) and `derive_seed(seed, step)` (splitmix64)
- [x] 1.2 Register `mod noise;` in `src/main.rs` and cover it with tests: same seed → same values, different seeds → different values, step seeds independent, sample is standard normal

## 2. Samplers

- [x] 2.1 Add `EulerAScheduler` to `src/schedulers.rs` with the reference Euler ancestral math (leading timesteps, interpolated sigma table, ancestral step)
- [x] 2.2 Make the ancestral step noise seeded in `EulerAScheduler` and `KarrasEulerAScheduler`; schedulers take the seed at construction
- [x] 2.3 Test that `EulerAScheduler` reproduces the library schedule (timesteps, initial noise sigma, `scale_model_input` per step) and that repeated runs with the same seed match while different seeds diverge, and that `Dpm2mKarrasScheduler` stays deterministic

## 3. Pipelines

- [x] 3.1 FLUX: build the initial latent with `noise::randn` from `args.seed`; drop the `noise_device` impl
- [x] 3.2 SDXL: build the initial latent with `noise::randn` from `args.seed`; construct the scheduler with the seed; drop the `noise_device` impl
- [x] 3.3 Remove `Pipeline::noise_device` and the `Device::set_seed`/CPU-warning block in `main.rs`

## 4. Docs and delivery

- [x] 4.1 Update `AGENTS.md`: `noise.rs` module row, seed row in the CLI table, runtime flow step, scheduler note, replaced "seed not reproducible on CPU" gotcha
- [x] 4.2 Run `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`
- [x] 4.3 `openspec validate deterministic-noise --strict`, then archive and push
