#![deny(clippy::unwrap_used)]

mod cache;
mod cli;
mod device;
mod flux;
mod hub;
mod image;
mod logger;
mod lora;
mod manifest;
mod noise;
mod pipeline;
mod progress;
mod safetensors_stream;
mod schedulers;
mod sdxl;
mod signals;
mod vae_tiling;

use cli::Args;

use anyhow::Result;
use candle_core::{DType, Device};
use clap::Parser;
use pipeline::{GenerateRequest, PreparedPipeline};
use tracing::info;

/// Result of processing one seed: the image either exists, failed (which
/// must not abort the batch), or the user interrupted the run.
enum SeedOutcome {
    Generated { elapsed_secs: f32 },
    Failed(anyhow::Error),
    Interrupted,
}

/// One seed's whole per-image boundary: directory setup, generation and the
/// (atomic) image write. Logging stays in `main` so an unwritable log can
/// never lose an already saved image.
fn process_seed(prepared: &dyn PreparedPipeline, seed: u64, output: &str) -> SeedOutcome {
    if signals::interrupted() {
        return SeedOutcome::Interrupted;
    }
    let started = std::time::Instant::now();
    let result = (|| -> Result<()> {
        if let Some(parent) = std::path::Path::new(output).parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let request = GenerateRequest {
            seed,
            output: output.to_string(),
        };
        prepared.generate(&request)
    })();
    match result {
        Ok(()) => SeedOutcome::Generated {
            elapsed_secs: started.elapsed().as_secs_f32(),
        },
        Err(_) if signals::interrupted() => SeedOutcome::Interrupted,
        Err(e) => SeedOutcome::Failed(e),
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        !(args.seed.is_some() && args.seed_range.is_some()),
        "--seed and --seed-range are mutually exclusive"
    );
    cli::validate_n_steps(args.n_steps)?;
    cli::validate_args(&args)?;
    signals::install();

    let builder = tracing_subscriber::fmt().with_env_filter(
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
    );
    if args.verbose {
        builder.init();
    } else {
        builder.without_time().with_target(false).init();
    }

    for warning in cli::ignored_flag_warnings(&args) {
        tracing::warn!("{warning}");
    }

    let device = device::pick_device(args.cpu);
    info!("Device: {:?}", device);

    let (seeds, seed_source) = if let Some(ref range_str) = args.seed_range {
        (cli::parse_seed_range(range_str)?, "range")
    } else if args.seed.is_some() {
        (vec![args.seed.unwrap_or_else(rand::random)], "explicit")
    } else {
        (vec![rand::random::<u64>()], "auto")
    };
    info!("Generating {} image(s)", seeds.len());

    let dtype: DType = args.dtype.map(DType::from).unwrap_or_else(|| {
        if matches!(device, Device::Cpu) {
            DType::F32
        } else {
            DType::BF16
        }
    });
    info!("Dtype: {:?}", dtype);

    // Load model weights once and reuse them across all seeds. `prepare`
    // consumes the unprepared builder and returns a prepared pipeline, so no
    // code path can call `generate` with unloaded weights or stale config.
    let prepared = pipeline::for_model(args.model).prepare(&args, &device, dtype)?;
    let description = prepared.description();
    let manifest = manifest::RunManifest::build(&args, &description, &device, seed_source);

    for seed in seeds {
        if signals::interrupted() {
            info!("Interrupted — stopping before seed {seed}");
            std::process::exit(130);
        }
        info!("--- Seed: {seed} ({seed_source}) ---");

        let output = cli::output_for_seed(&args.output, seed);
        match process_seed(prepared.as_ref(), seed, &output) {
            SeedOutcome::Interrupted => {
                info!("Interrupted during seed {seed} — stopping");
                std::process::exit(130);
            }
            SeedOutcome::Generated { elapsed_secs } => {
                info!("Total time: {:.1}s", elapsed_secs);
                // The image is already atomically in place; a log I/O error is
                // reported but must not abort the rest of the batch.
                if let Err(log_err) =
                    logger::write_log_entry(&output, &manifest, seed, elapsed_secs)
                {
                    tracing::warn!("Failed to write run log: {log_err:#}");
                }
            }
            SeedOutcome::Failed(e) => {
                tracing::error!("Seed {seed} failed: {e:#}");
                if let Err(log_err) = logger::write_log_failure(&output, &manifest, seed, &e) {
                    tracing::warn!("Failed to write failure log: {log_err:#}");
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::PreparedDescription;

    struct FakePipeline {
        fail: bool,
        expected_output: String,
    }

    impl PreparedPipeline for FakePipeline {
        fn generate(&self, request: &GenerateRequest) -> Result<()> {
            assert_eq!(request.output, self.expected_output);
            if self.fail {
                anyhow::bail!("injected failure");
            }
            Ok(())
        }

        fn description(&self) -> PreparedDescription {
            PreparedDescription {
                height: 1,
                width: 1,
                steps: 1,
                dtype: DType::F32,
                weights: Vec::new(),
            }
        }
    }

    fn unique_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "etch-outcome-{tag}-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn seed_outcome_succeeds_and_creates_the_parent_directory() {
        let dir = unique_dir("ok");
        let output = dir.join("nested/out.png");
        let out = output.to_str().expect("utf8 path").to_string();
        let pipeline = FakePipeline {
            fail: false,
            expected_output: out.clone(),
        };
        let outcome = process_seed(&pipeline, 7, &out);
        assert!(matches!(outcome, SeedOutcome::Generated { .. }));
        assert!(output.parent().expect("parent").is_dir());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn seed_outcome_reports_a_generation_failure_instead_of_aborting() {
        let dir = unique_dir("fail");
        let output = dir.join("out.png");
        let out = output.to_str().expect("utf8 path").to_string();
        let pipeline = FakePipeline {
            fail: true,
            expected_output: out.clone(),
        };
        match process_seed(&pipeline, 7, &out) {
            SeedOutcome::Failed(e) => assert!(format!("{e:#}").contains("injected failure")),
            other => panic!(
                "expected Failed, got {}",
                match other {
                    SeedOutcome::Generated { .. } => "Generated",
                    SeedOutcome::Interrupted => "Interrupted",
                    SeedOutcome::Failed(_) => "Failed",
                }
            ),
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn seed_outcome_reports_a_mkdir_failure_instead_of_aborting() {
        let dir = unique_dir("mkdir");
        // A regular file where the output's parent directory should be makes
        // create_dir_all fail.
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"not a directory").expect("write blocker");
        let out = blocker.join("nested/out.png");
        let pipeline = FakePipeline {
            fail: false,
            expected_output: out.to_str().expect("utf8 path").to_string(),
        };
        let outcome = process_seed(&pipeline, 7, out.to_str().expect("utf8 path"));
        assert!(matches!(outcome, SeedOutcome::Failed(_)));
        std::fs::remove_dir_all(&dir).ok();
    }
}
