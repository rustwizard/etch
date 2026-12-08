## MODIFIED Requirements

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
