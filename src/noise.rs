//! Deterministic noise shared by both pipelines.
//!
//! Every random tensor is generated on the host from a seeded ChaCha12
//! generator and then copied to the compute device. Generating on the host is
//! what makes `--seed` work on the CPU and on GGUF runs, where candle cannot
//! seed the device generator, and it gives every backend the same noise values.

use candle_core::{Device, Result, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Mixes a user seed with a sampler step so each step draws independent noise
/// without the scheduler keeping mutable RNG state.
pub(crate) fn derive_seed(seed: u64, step: usize) -> u64 {
    splitmix64(seed ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Standard-normal noise derived from `seed`, materialized on the CPU and then
/// moved to `device`.
///
/// The values are Box–Muller transforms of f64 uniforms cast to f32 once, so a
/// given seed produces the same tensor on every backend for a given build.
pub(crate) fn randn(seed: u64, dims: &[usize], device: &Device) -> Result<Tensor> {
    let mut rng = StdRng::seed_from_u64(seed);
    let numel: usize = dims.iter().product();
    let mut data = Vec::with_capacity(numel);
    while data.len() < numel {
        // `1 - u` keeps u1 in (0, 1] so `ln` is always finite.
        let u1 = 1.0 - rng.gen_range(0.0f64..1.0f64);
        let u2 = rng.gen_range(0.0f64..1.0f64);
        let mag = (-2.0 * u1.ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * u2).sin_cos();
        data.push((mag * cos) as f32);
        if data.len() < numel {
            data.push((mag * sin) as f32);
        }
    }
    Tensor::from_slice(&data, dims, &Device::Cpu)?.to_device(device)
}

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut x = z;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(seed: u64) -> Vec<f32> {
        randn(seed, &[64, 128], &Device::Cpu)
            .expect("noise")
            .flatten_all()
            .expect("flatten")
            .to_vec1::<f32>()
            .expect("to_vec1")
    }

    #[test]
    fn same_seed_produces_the_same_noise() {
        assert_eq!(values(7), values(7));
    }

    #[test]
    fn different_seeds_produce_different_noise() {
        assert_ne!(values(7), values(8));
    }

    #[test]
    fn derived_step_seeds_are_independent() {
        assert_ne!(derive_seed(7, 0), derive_seed(7, 1));
        assert_ne!(derive_seed(7, 0), derive_seed(8, 0));
        assert_eq!(derive_seed(7, 3), derive_seed(7, 3));
    }

    #[test]
    fn noise_is_standard_normal() {
        let v = values(42);
        let n = v.len() as f32;
        let mean = v.iter().sum::<f32>() / n;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
        assert!(mean.abs() < 0.1, "mean {mean}");
        assert!((var.sqrt() - 1.0).abs() < 0.1, "std {}", var.sqrt());
    }
}
