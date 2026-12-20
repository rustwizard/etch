use anyhow::Result;
use candle_core::Tensor;

/// Index-addressed scheduler interface used by the SDXL denoising loop.
///
/// The `step` parameter of every method is the **step index**
/// (`0..timesteps().len()`), not the timestep value. Timesteps are only model
/// conditioning inputs and may repeat (e.g. `n_steps = 2` produces `[t, t]`),
/// so they must never be used to look up a schedule position.
///
/// # Statefulness
///
/// `step` advances per-scheduler state: the ancestral samplers consume a
/// per-call `step_count` to derive their noise, and `Dpm2mKarrasScheduler`
/// keeps the previous denoised estimate for its 2nd-order correction. Call
/// `step` exactly once per index, in increasing order, and after any
/// `scale_model_input` call for that step. `scale_model_input` is stateless
/// and must receive the unscaled sample (as `generate_sdxl` does); `step`
/// also receives the unscaled sample, while the model consumes the scaled
/// input.
pub trait StepScheduler {
    /// Conditioning timestep for each step, in order.
    fn timesteps(&self) -> &[usize];

    /// Initial noise scale applied to the starting latent.
    fn init_noise_sigma(&self) -> f64;

    /// Scale the model input for `step`.
    fn scale_model_input(&self, sample: Tensor, step: usize) -> candle_core::Result<Tensor>;

    /// Advance the schedule by `step`.
    fn step(
        &mut self,
        model_output: &Tensor,
        step: usize,
        sample: &Tensor,
    ) -> candle_core::Result<Tensor>;
}

// ScaledLinear beta schedule used by both SDXL Karras schedulers.
// Returns (all_sigmas, sigma_max, sigma_min) for n_steps inference steps.
pub(crate) fn build_sdxl_sigmas(n_steps: usize) -> (Vec<f64>, f64, f64) {
    const BETA_START: f64 = 0.00085;
    const BETA_END: f64 = 0.012;
    const TRAIN_STEPS: usize = 1000;
    const STEPS_OFFSET: usize = 1;

    let mut cumprod = 1.0f64;
    let all_sigmas: Vec<f64> = (0..TRAIN_STEPS)
        .map(|i| {
            let t = i as f64 / (TRAIN_STEPS - 1) as f64;
            let b = BETA_START.sqrt() + t * (BETA_END.sqrt() - BETA_START.sqrt());
            cumprod *= 1.0 - b * b;
            ((1.0 - cumprod) / cumprod).sqrt()
        })
        .collect();

    let step_ratio = TRAIN_STEPS / n_steps;
    // Clamp indices: for n_steps=1 the raw index (step_ratio + STEPS_OFFSET)
    // is 1001, past the end of the 1000-entry table. The schedule degenerates
    // (sigma_min = sigma_max) but must not panic and must stay ordered.
    let min_idx = (step_ratio + STEPS_OFFSET).min(TRAIN_STEPS - 1);
    let max_idx = ((n_steps - 1) * step_ratio + STEPS_OFFSET)
        .min(TRAIN_STEPS - 1)
        .max(min_idx);
    let sigma_max = all_sigmas[max_idx];
    let sigma_min = all_sigmas[min_idx];
    (all_sigmas, sigma_max, sigma_min)
}

// Map a Karras sigma back to the nearest discrete timestep in the original
// schedule. all_sigmas is monotone-increasing (sigma grows with timestep).
fn sigma_to_t(sigma: f64, all_sigmas: &[f64]) -> usize {
    let idx = all_sigmas.partition_point(|&s| s < sigma);
    if idx == 0 {
        return 0;
    }
    if idx >= all_sigmas.len() {
        return all_sigmas.len() - 1;
    }
    if (all_sigmas[idx - 1] - sigma).abs() <= (all_sigmas[idx] - sigma).abs() {
        idx - 1
    } else {
        idx
    }
}

// Build the Karras sigma schedule and the matching UNet timesteps.
pub(crate) fn build_karras_schedule(
    n_steps: usize,
    all_sigmas: &[f64],
    sigma_max: f64,
    sigma_min: f64,
) -> (Vec<f64>, Vec<usize>) {
    const RHO: f64 = 7.0;
    let min_inv_rho = sigma_min.powf(1.0 / RHO);
    let max_inv_rho = sigma_max.powf(1.0 / RHO);
    let mut sigmas: Vec<f64> = (0..n_steps)
        .map(|i| {
            let u = i as f64 / (n_steps - 1).max(1) as f64;
            (max_inv_rho + u * (min_inv_rho - max_inv_rho)).powf(RHO)
        })
        .collect();
    sigmas.push(0.0);
    // For each Karras sigma find the UNet timestep with the matching noise level.
    let timesteps: Vec<usize> = sigmas[..n_steps]
        .iter()
        .map(|&s| sigma_to_t(s, all_sigmas))
        .collect();
    (sigmas, timesteps)
}

fn check_step(steps: usize, step: usize) -> candle_core::Result<()> {
    if step < steps {
        Ok(())
    } else {
        Err(candle_core::Error::Msg(format!(
            "step index {step} out of range for schedule with {steps} steps"
        )))
    }
}

// Linear interpolation matching the reference scheduler's `interp`: piecewise
// linear over the sigma table, evaluated at the integer training timesteps.
fn linear_interp(xs: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    xs.iter()
        .map(|&x| {
            let hi = xp.partition_point(|&p| p <= x).min(xp.len() - 1);
            if hi == 0 {
                return fp[0];
            }
            let lo = hi - 1;
            let t = (x - xp[lo]) / (xp[hi] - xp[lo]);
            fp[lo] + t * (fp[hi] - fp[lo])
        })
        .collect()
}

/// Builds the leading-spaced Euler ancestral schedule used by `euler-a`:
/// sigmas interpolated from the 1000-step scaled-linear table at the leading
/// training timesteps, plus the initial noise sigma of the reference scheduler.
fn build_euler_a_schedule(n_steps: usize) -> (Vec<f64>, Vec<usize>, f64) {
    const TRAIN_STEPS: usize = 1000;
    const STEPS_OFFSET: usize = 1;

    let (all_sigmas, _, _) = build_sdxl_sigmas(n_steps);
    let step_ratio = TRAIN_STEPS / n_steps;
    let timesteps: Vec<usize> = (0..n_steps)
        .map(|s| s * step_ratio + STEPS_OFFSET)
        .rev()
        .collect();
    let xs: Vec<f64> = timesteps.iter().map(|&t| t as f64).collect();
    let xp: Vec<f64> = (0..all_sigmas.len()).map(|i| i as f64).collect();
    let mut sigmas = linear_interp(&xs, &xp, &all_sigmas);
    sigmas.push(0.0);
    let sigma_max = sigmas.iter().copied().fold(0.0f64, f64::max);
    (sigmas, timesteps, (sigma_max * sigma_max + 1.0).sqrt())
}

// ─────────────────────────────────────────────────────────────────────────────
// Euler ancestral (non-Karras)
//
// The reference implementation lives in the sampling library, but its step
// draws noise from the device generator, which cannot be seeded on the CPU.
// This is the same math with host-seeded step noise.
// ─────────────────────────────────────────────────────────────────────────────

pub struct EulerAScheduler {
    sigmas: Vec<f64>,
    timesteps: Vec<usize>,
    init_noise_sigma: f64,
    seed: u64,
    step_count: u64,
}

impl EulerAScheduler {
    pub fn new(n_steps: usize, seed: u64) -> Result<Self> {
        let (sigmas, timesteps, init_noise_sigma) = build_euler_a_schedule(n_steps);
        Ok(Self {
            sigmas,
            timesteps,
            init_noise_sigma,
            seed,
            step_count: 0,
        })
    }
}

impl StepScheduler for EulerAScheduler {
    fn timesteps(&self) -> &[usize] {
        &self.timesteps
    }

    fn init_noise_sigma(&self) -> f64 {
        self.init_noise_sigma
    }

    fn scale_model_input(&self, sample: Tensor, step: usize) -> candle_core::Result<Tensor> {
        check_step(self.sigmas.len().saturating_sub(1), step)?;
        let sigma = self.sigmas[step];
        sample / (sigma * sigma + 1.0).sqrt()
    }

    fn step(
        &mut self,
        model_output: &Tensor,
        step: usize,
        sample: &Tensor,
    ) -> candle_core::Result<Tensor> {
        check_step(self.sigmas.len().saturating_sub(1), step)?;
        let i = step;
        let sigma_from = self.sigmas[i];
        let sigma_to = self.sigmas[i + 1];

        // Predicted denoised sample (epsilon prediction).
        let pred_x0 = (sample - (model_output * sigma_from)?)?;

        // Stochastic split: sigma_up^2 + sigma_down^2 = sigma_to^2.
        let sigma_up = (sigma_to * sigma_to * (sigma_from * sigma_from - sigma_to * sigma_to)
            / (sigma_from * sigma_from))
            .sqrt();
        let sigma_down = (sigma_to * sigma_to - sigma_up * sigma_up).sqrt();

        let derivative = ((sample - pred_x0)? / sigma_from)?;
        let prev_sample = (sample + (derivative * (sigma_down - sigma_from))?)?;
        let dims = prev_sample.dims().to_vec();
        let noise = crate::noise::randn(
            crate::noise::derive_seed(self.seed, self.step_count as usize),
            &dims,
            prev_sample.device(),
        )?
        .to_dtype(prev_sample.dtype())?;
        self.step_count += 1;
        prev_sample + (noise * sigma_up)?
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Karras sigma schedule wrapped around EulerA steps
// ─────────────────────────────────────────────────────────────────────────────

pub struct KarrasEulerAScheduler {
    sigmas: Vec<f64>,
    timesteps: Vec<usize>,
    init_noise_sigma: f64,
    seed: u64,
    step_count: u64,
}

impl KarrasEulerAScheduler {
    pub fn new(n_steps: usize, seed: u64) -> Result<Self> {
        let (all_sigmas, sigma_max, sigma_min) = build_sdxl_sigmas(n_steps);
        let (sigmas, timesteps) = build_karras_schedule(n_steps, &all_sigmas, sigma_max, sigma_min);
        let init_noise_sigma = (sigma_max * sigma_max + 1.0).sqrt();
        Ok(Self {
            sigmas,
            timesteps,
            init_noise_sigma,
            seed,
            step_count: 0,
        })
    }
}

impl StepScheduler for KarrasEulerAScheduler {
    fn timesteps(&self) -> &[usize] {
        &self.timesteps
    }

    fn init_noise_sigma(&self) -> f64 {
        self.init_noise_sigma
    }

    fn scale_model_input(&self, sample: Tensor, step: usize) -> candle_core::Result<Tensor> {
        check_step(self.sigmas.len().saturating_sub(1), step)?;
        let sigma = self.sigmas[step];
        sample / (sigma * sigma + 1.0).sqrt()
    }

    fn step(
        &mut self,
        model_output: &Tensor,
        step: usize,
        sample: &Tensor,
    ) -> candle_core::Result<Tensor> {
        check_step(self.sigmas.len().saturating_sub(1), step)?;
        let i = step;
        let sigma_from = self.sigmas[i];
        let sigma_to = self.sigmas[i + 1];

        // Predicted denoised sample (epsilon prediction)
        let pred_x0 = (sample - (model_output * sigma_from)?)?;

        // Stochastic noise split: sigma_up^2 + sigma_down^2 = sigma_to^2
        let sigma_up = (sigma_to * sigma_to * (sigma_from * sigma_from - sigma_to * sigma_to)
            / (sigma_from * sigma_from))
            .sqrt();
        let sigma_down = (sigma_to * sigma_to - sigma_up * sigma_up).sqrt();

        let derivative = ((sample - pred_x0)? / sigma_from)?;
        let prev_sample = (sample + (derivative * (sigma_down - sigma_from))?)?;
        let dims = prev_sample.dims().to_vec();
        let noise = crate::noise::randn(
            crate::noise::derive_seed(self.seed, self.step_count as usize),
            &dims,
            prev_sample.device(),
        )?
        .to_dtype(prev_sample.dtype())?;
        self.step_count += 1;
        prev_sample + (noise * sigma_up)?
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// DPM++ 2M Karras scheduler
// Pure-sigma parameterisation: x = x₀ + σ·ε (α ≡ 1).
// scale_model_input normalises to unit variance, matching the EulerA convention.
// ─────────────────────────────────────────────────────────────────────────────

pub struct Dpm2mKarrasScheduler {
    sigmas: Vec<f64>,
    timesteps: Vec<usize>,
    prev_denoised: Option<Tensor>,
}

impl Dpm2mKarrasScheduler {
    pub fn new(n_steps: usize) -> Result<Self> {
        let (all_sigmas, sigma_max, sigma_min) = build_sdxl_sigmas(n_steps);
        let (sigmas, timesteps) = build_karras_schedule(n_steps, &all_sigmas, sigma_max, sigma_min);
        Ok(Self {
            sigmas,
            timesteps,
            prev_denoised: None,
        })
    }
}

impl StepScheduler for Dpm2mKarrasScheduler {
    fn timesteps(&self) -> &[usize] {
        &self.timesteps
    }

    fn scale_model_input(&self, sample: Tensor, step: usize) -> candle_core::Result<Tensor> {
        check_step(self.sigmas.len().saturating_sub(1), step)?;
        let sigma = self.sigmas[step];
        sample / (sigma * sigma + 1.0).sqrt()
    }

    fn init_noise_sigma(&self) -> f64 {
        let s = self.sigmas[0];
        (s * s + 1.0).sqrt()
    }

    fn step(
        &mut self,
        model_output: &Tensor,
        step: usize,
        sample: &Tensor,
    ) -> candle_core::Result<Tensor> {
        check_step(self.sigmas.len().saturating_sub(1), step)?;
        let i = step;
        let sigma_from = self.sigmas[i];
        let sigma_to = self.sigmas[i + 1];

        // x₀ estimate: D₀ = x - σ·ε  (pure-sigma, α ≡ 1)
        let denoised = (sample - (model_output * sigma_from)?)?;

        let x_next = if sigma_to == 0.0 {
            denoised.clone()
        } else {
            // h = ln(σ_from/σ_to) > 0, ratio = σ_to/σ_from = exp(-h)
            let h = sigma_from.ln() - sigma_to.ln();
            let ratio = sigma_to / sigma_from;

            match self.prev_denoised.take() {
                None => {
                    // 1st order (exact solution to the sigma-space ODE with constant D₀)
                    ((sample * ratio)? + (&denoised * (1.0 - ratio))?)?
                }
                Some(prev_d) => {
                    // 2nd order DPM++ 2M midpoint correction
                    // D₁ = (D₀ - D₀_prev) / r,  denoised_d = D₀ + ½·D₁
                    let h_last = self.sigmas[i - 1].ln() - sigma_from.ln();
                    let r = h_last / h;
                    let c1 = 1.0 + 1.0 / (2.0 * r);
                    let c2 = 1.0 / (2.0 * r);
                    let denoised_d = ((&denoised * c1)? - (&prev_d * c2)?)?;
                    ((sample * ratio)? + (denoised_d * (1.0 - ratio))?)?
                }
            }
        };

        self.prev_denoised = Some(denoised);
        Ok(x_next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn single_step_does_not_panic() {
        // n_steps=1 pushes the min index past the 1000-entry table; clamping
        // must keep it in bounds and the schedule ordered.
        let (all_sigmas, sigma_max, sigma_min) = build_sdxl_sigmas(1);
        assert!(sigma_max >= sigma_min);
        let (sigmas, timesteps) = build_karras_schedule(1, &all_sigmas, sigma_max, sigma_min);
        assert_eq!(sigmas.len(), 2); // one step + terminal 0.0
        assert_eq!(sigmas[1], 0.0);
        assert_eq!(timesteps.len(), 1);
    }

    #[test]
    fn karras_sigmas_decrease_to_zero() {
        for n_steps in [2, 4, 20, 30, 50, 1000] {
            let (all_sigmas, sigma_max, sigma_min) = build_sdxl_sigmas(n_steps);
            let (sigmas, _) = build_karras_schedule(n_steps, &all_sigmas, sigma_max, sigma_min);
            assert_eq!(sigmas.len(), n_steps + 1, "n_steps={n_steps}");
            assert_eq!(*sigmas.last().expect("non-empty"), 0.0);
            assert!(sigmas[0] > 0.0, "n_steps={n_steps}");
            for w in sigmas.windows(2) {
                // Non-strict: for small n_steps (e.g. 2) sigma_max == sigma_min
                // by construction of the timestep spacing, so the leading
                // sigmas can be equal. Strict decrease holds for typical counts.
                assert!(
                    w[0] >= w[1],
                    "sigmas must not increase (n_steps={n_steps}): {} < {}",
                    w[0],
                    w[1]
                );
            }
            if n_steps >= 4 {
                for w in sigmas[..n_steps].windows(2) {
                    assert!(w[0] > w[1], "strict decrease expected (n_steps={n_steps})");
                }
            }
        }
    }

    #[test]
    fn sigma_bounds_are_ordered_and_positive() {
        for n_steps in [1, 2, 20, 50] {
            let (_, sigma_max, sigma_min) = build_sdxl_sigmas(n_steps);
            assert!(sigma_min > 0.0, "n_steps={n_steps}");
            assert!(sigma_max >= sigma_min, "n_steps={n_steps}");
        }
    }

    #[test]
    fn timesteps_map_into_training_range() {
        let (all_sigmas, sigma_max, sigma_min) = build_sdxl_sigmas(20);
        let (_, timesteps) = build_karras_schedule(20, &all_sigmas, sigma_max, sigma_min);
        for t in timesteps {
            assert!(t < 1000, "timestep {t} outside training range");
        }
    }

    #[test]
    fn sigma_to_t_picks_nearest() {
        let grid = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(sigma_to_t(0.4, &grid), 0);
        assert_eq!(sigma_to_t(0.6, &grid), 1);
        assert_eq!(sigma_to_t(2.5, &grid), 2); // tie goes to the lower index
        assert_eq!(sigma_to_t(99.0, &grid), 3);
        assert_eq!(sigma_to_t(-99.0, &grid), 0);
    }

    #[test]
    fn euler_a_matches_reference_schedule() {
        use candle_transformers::models::stable_diffusion::euler_ancestral_discrete::{
            EulerAncestralDiscreteScheduler, EulerAncestralDiscreteSchedulerConfig,
        };
        use candle_transformers::models::stable_diffusion::schedulers::PredictionType;
        use candle_transformers::models::stable_diffusion::schedulers::Scheduler as _;

        for n_steps in [1usize, 2, 4, 20] {
            let ours = EulerAScheduler::new(n_steps, 7).expect("scheduler");
            let reference = EulerAncestralDiscreteScheduler::new(
                n_steps,
                EulerAncestralDiscreteSchedulerConfig {
                    prediction_type: PredictionType::Epsilon,
                    ..Default::default()
                },
            )
            .expect("reference scheduler");

            assert_eq!(ours.timesteps(), reference.timesteps(), "n_steps={n_steps}");
            assert!(
                (ours.init_noise_sigma() - reference.init_noise_sigma()).abs() < 1e-9,
                "n_steps={n_steps}"
            );

            // scale_model_input is sample / sqrt(sigma^2 + 1); comparing it at
            // every step verifies the interpolated sigma table.
            for (step, &t) in ours.timesteps().to_vec().iter().enumerate() {
                let sample = Tensor::ones((1, 1, 2, 2), DType::F32, &Device::Cpu).expect("tensor");
                let a = ours
                    .scale_model_input(sample.clone(), step)
                    .expect("scale ours");
                let b = reference
                    .scale_model_input(sample, t)
                    .expect("scale reference");
                assert_eq!(
                    a.flatten_all()
                        .expect("flat")
                        .to_vec1::<f32>()
                        .expect("vec"),
                    b.flatten_all()
                        .expect("flat")
                        .to_vec1::<f32>()
                        .expect("vec"),
                    "n_steps={n_steps} timestep={t}"
                );
            }
        }
    }

    /// Mirrors the production loop in `generate_sdxl`: the model consumes the
    /// scaled input, while `step` receives the unscaled sample.
    fn run_steps_with_output(
        mut scheduler: Box<dyn StepScheduler>,
        sample: &Tensor,
        model_output: &Tensor,
    ) -> Vec<f32> {
        let mut cur = sample.clone();
        for step in 0..scheduler.timesteps().len() {
            let _model_input = scheduler
                .scale_model_input(cur.clone(), step)
                .expect("scale");
            cur = scheduler.step(model_output, step, &cur).expect("step");
        }
        cur.flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec")
    }

    fn run_steps(scheduler: Box<dyn StepScheduler>, sample: &Tensor) -> Vec<f32> {
        let zeros = Tensor::zeros_like(sample).expect("zeros");
        run_steps_with_output(scheduler, sample, &zeros)
    }

    #[test]
    fn ancestral_samplers_are_seeded() {
        let sample = Tensor::ones((1, 4, 2, 2), DType::F32, &Device::Cpu).expect("tensor");

        let euler = |seed: u64| {
            let s = EulerAScheduler::new(4, seed).expect("scheduler");
            run_steps(Box::new(s), &sample)
        };
        assert_eq!(euler(7), euler(7), "same seed must reproduce every step");
        assert_ne!(euler(7), euler(8), "different seeds must differ");

        let karras = |seed: u64| {
            let s = KarrasEulerAScheduler::new(4, seed).expect("scheduler");
            run_steps(Box::new(s), &sample)
        };
        assert_eq!(karras(7), karras(7));
        assert_ne!(karras(7), karras(8));
    }

    #[test]
    fn karras_schedulers_step_by_index_with_duplicate_timesteps() {
        let dev = Device::Cpu;
        let sample = Tensor::ones((1, 4, 2, 2), DType::F32, &dev).expect("tensor");
        // A nonzero model output makes the old timestep lookup observably
        // different: with zeros both the old and new samplers return 1.0.
        let model_output = Tensor::ones((1, 4, 2, 2), DType::F32, &dev).expect("tensor");

        let karras = KarrasEulerAScheduler::new(2, 7).expect("scheduler");
        assert_eq!(karras.timesteps().len(), 2);
        assert_eq!(
            karras.timesteps()[0],
            karras.timesteps()[1],
            "n_steps=2 must produce duplicate timesteps"
        );
        assert_eq!(karras.sigmas.len(), 3);
        assert_eq!(karras.sigmas[0], karras.sigmas[1]);
        let sigma = karras.sigmas[0];
        let out = run_steps_with_output(Box::new(karras), &sample, &model_output);
        // Step 0 is a σ→σ no-op; step 1 applies the terminal σ→0. With
        // sample=1 and model_output=1 the final latent is 1−σ ≈ −0.62369208
        // (the buggy timestep lookup collapsed step 1 onto step 0 and left 1.0).
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        for v in &out {
            assert!(
                (*v - (1.0 - sigma) as f32).abs() < 1e-5,
                "Karras-Euler n=2 final {v} != 1-σ={}",
                1.0 - sigma
            );
        }
        assert!((sigma - 1.6236920815).abs() < 1e-6, "sigma={sigma}");
        // Explicit known values from the review: 1−σ = −0.6236920815.
        let expected = (1.0f64 - 1.6236920815) as f32;
        assert!(
            (out[0] - expected).abs() < 1e-5,
            "out={} expected={expected}",
            out[0]
        );

        let dpm = Dpm2mKarrasScheduler::new(2).expect("scheduler");
        assert_eq!(dpm.timesteps().len(), 2);
        assert_eq!(
            dpm.timesteps()[0],
            dpm.timesteps()[1],
            "n_steps=2 must produce duplicate timesteps"
        );
        // Before the fix this indexed sigmas[usize::MAX] on the second step.
        let out = run_steps_with_output(Box::new(dpm), &sample, &model_output);
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        for v in &out {
            assert!(
                (*v - (1.0 - sigma) as f32).abs() < 1e-5,
                "DPM++ 2M n=2 final {v} != 1-σ"
            );
        }
    }

    #[test]
    fn karras_scale_model_input_respects_step_index_on_duplicate_timesteps() {
        // n_steps=143 has timesteps[140] == timesteps[141] (both 8) but
        // sigmas[140] != sigmas[141]; a value lookup would scale both by
        // sigmas[140].
        let dev = Device::Cpu;
        let sample = Tensor::ones((1, 1, 1, 1), DType::F32, &dev).expect("tensor");
        let karras = KarrasEulerAScheduler::new(143, 7).expect("karras scheduler");
        assert_eq!(karras.timesteps()[140], karras.timesteps()[141]);
        assert_ne!(karras.sigmas[140], karras.sigmas[141]);
        let s140 = karras.sigmas[140];
        let s141 = karras.sigmas[141];
        let expect = |sigma: f64| (1.0f64 / (sigma * sigma + 1.0).sqrt()) as f32;

        let a = karras
            .scale_model_input(sample.clone(), 140)
            .expect("scale 140")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec")[0];
        let b = karras
            .scale_model_input(sample.clone(), 141)
            .expect("scale 141")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec")[0];
        assert!(
            (a - expect(s140)).abs() < 1e-5,
            "a={a} expect={}",
            expect(s140)
        );
        assert!(
            (b - expect(s141)).abs() < 1e-5,
            "b={b} expect={}",
            expect(s141)
        );
        assert!((a - 0.995902).abs() < 1e-5, "n=143 step 140 scale a={a}");
        assert!((b - 0.996233).abs() < 1e-5, "n=143 step 141 scale b={b}");
        assert!((a - b).abs() > 1e-4, "a={a} b={b} must differ");

        let dpm = Dpm2mKarrasScheduler::new(143).expect("dpm2m scheduler");
        assert_eq!(dpm.timesteps()[140], dpm.timesteps()[141]);
        assert_ne!(dpm.sigmas[140], dpm.sigmas[141]);
        let c = dpm
            .scale_model_input(sample.clone(), 140)
            .expect("dpm scale 140")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec")[0];
        let d = dpm
            .scale_model_input(sample, 141)
            .expect("dpm scale 141")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec")[0];
        assert!((c - expect(s140)).abs() < 1e-5, "c={c}");
        assert!((d - expect(s141)).abs() < 1e-5, "d={d}");
        assert!((c - d).abs() > 1e-4, "c={c} d={d} must differ");
    }

    #[test]
    fn every_step_count_survives_the_full_loop() {
        let sample = Tensor::ones((1, 1, 1, 1), DType::F32, &Device::Cpu).expect("tensor");
        for n_steps in 1usize..=1000 {
            let karras = KarrasEulerAScheduler::new(n_steps, 1).expect("karras euler");
            assert_eq!(karras.timesteps().len(), n_steps);
            let out = run_steps(Box::new(karras), &sample);
            assert!(out.iter().all(|v| v.is_finite()), "n_steps={n_steps}");

            let dpm = Dpm2mKarrasScheduler::new(n_steps).expect("dpm2m");
            assert_eq!(dpm.timesteps().len(), n_steps);
            let out = run_steps(Box::new(dpm), &sample);
            assert!(out.iter().all(|v| v.is_finite()), "n_steps={n_steps}");

            let euler = EulerAScheduler::new(n_steps, 1).expect("euler a");
            assert_eq!(euler.timesteps().len(), n_steps);
            let out = run_steps(Box::new(euler), &sample);
            assert!(out.iter().all(|v| v.is_finite()), "n_steps={n_steps}");
        }
    }

    #[test]
    fn step_index_out_of_range_is_an_error_not_a_panic() {
        let sample = Tensor::ones((1, 1, 1, 1), DType::F32, &Device::Cpu).expect("tensor");
        let zeros = Tensor::zeros_like(&sample).expect("zeros");
        let mut dpm = Dpm2mKarrasScheduler::new(2).expect("dpm2m");
        assert!(dpm.scale_model_input(sample.clone(), 2).is_err());
        assert!(dpm.step(&zeros, 2, &sample).is_err());
        let mut karras = KarrasEulerAScheduler::new(2, 1).expect("karras euler");
        assert!(karras.step(&zeros, 2, &sample).is_err());
        let mut euler = EulerAScheduler::new(2, 1).expect("euler a");
        assert!(euler.step(&zeros, 2, &sample).is_err());
    }

    #[test]
    fn dpm2m_steps_are_deterministic() {
        let sample = Tensor::ones((1, 4, 2, 2), DType::F32, &Device::Cpu).expect("tensor");
        let run = || {
            let s = Dpm2mKarrasScheduler::new(4).expect("scheduler");
            run_steps(Box::new(s), &sample)
        };
        assert_eq!(run(), run());
    }
}
