use anyhow::Result;
use candle_core::DType;
use clap::Parser;

#[derive(Parser, Clone)]
#[command(author, version, about, long_about = None)]
pub struct Args {
    #[arg(long, default_value = "A rusty robot walking on a beach")]
    pub prompt: String,

    /// Negative prompt (SDXL only).
    #[arg(long, default_value = "")]
    pub uncond_prompt: String,

    /// Height in pixels. Default: 768 (FLUX) or 1024 (SDXL).
    #[arg(long)]
    pub height: Option<usize>,

    /// Width in pixels. Default: 1360 (FLUX) or 1024 (SDXL).
    #[arg(long)]
    pub width: Option<usize>,

    /// Denoising steps. Default: 4 (schnell), 50 (dev), 20 (araminta).
    #[arg(long)]
    pub n_steps: Option<usize>,

    #[arg(long)]
    pub seed: Option<u64>,

    /// Generate a batch of images with seeds in range [start,end], e.g. 0-100
    #[arg(long, value_name = "START-END")]
    pub seed_range: Option<String>,

    #[arg(long)]
    pub output: Option<String>,

    #[arg(long, value_enum, default_value = "schnell")]
    pub model: Model,

    /// Classifier-free guidance scale (SDXL only, default 7.5).
    #[arg(long, default_value_t = 7.5)]
    pub guidance_scale: f64,

    /// Force CPU instead of Metal.
    #[arg(long)]
    pub cpu: bool,

    /// Path to a LoRA .safetensors file (SDXL only).
    #[arg(long)]
    pub lora: Option<String>,

    /// LoRA strength, 0.0–1.0 (default 1.0).
    #[arg(long, default_value_t = 1.0)]
    pub lora_scale: f64,

    /// Path to a local model directory in diffusers format (SDXL only).
    /// Overrides HuggingFace download. Convert with:
    ///   diffusers StableDiffusionXLPipeline.from_single_file(...).save_pretrained(path)
    #[arg(long)]
    pub local_model: Option<String>,

    /// CLIP skip: number of layers to skip from the end of the text encoder (SDXL only).
    /// 1 = last layer (default), 2 = penultimate, 3–4 = earlier layers.
    #[arg(long, default_value_t = 1)]
    pub clip_skip: usize,

    /// Sampler (SDXL only).
    #[arg(long, value_enum, default_value = "euler-a")]
    pub scheduler: SamplerType,

    /// Path to a local FLUX GGUF file (e.g. flux1-schnell-Q8_0.gguf). Skips HF download.
    #[arg(long)]
    pub gguf: Option<String>,

    /// Quantization level for schnell-gguf / dev-gguf models (default: q8).
    #[arg(long, value_enum, default_value = "q8")]
    pub quantization: Quantization,

    /// Tensor dtype for model weights (default: bf16 on Metal, f32 on CPU).
    /// BF16 halves memory vs F32 with negligible quality loss. GGUF ignores this flag.
    #[arg(long, value_enum)]
    pub dtype: Option<DtypeArg>,

    /// Force VAE decode on CPU. Slower (~10–30s on 1024×1024) but avoids the
    /// Metal pool peak from VAE intermediate activations — useful on tight memory.
    #[arg(long)]
    pub vae_cpu: bool,

    /// Guidance scale for FLUX.1-dev (ignored for schnell, which is distilled and needs no guidance).
    /// Typical range 1.0–5.0. Default: 3.5.
    #[arg(long, default_value_t = 3.5)]
    pub flux_guidance: f64,

    /// Enable verbose logging: show timestamps and module targets.
    #[arg(long)]
    pub verbose: bool,

    /// Load text encoders sequentially instead of in parallel.
    /// Reduces peak RAM/VRAM during text encoding (~9 GB savings on FLUX,
    /// one encoder at a time on SDXL) at the cost of slightly slower startup.
    #[arg(long)]
    pub sequential_te: bool,

    /// Tile size for VAE decode in latent pixels (default: 0 = disabled).
    /// Tiling reduces VAE VRAM usage for large images.
    /// Recommended: 64 for SDXL (latent = image/8), 128 for FLUX (latent = image/2).
    #[arg(long, default_value_t = 0)]
    pub vae_tile_size: usize,

    /// Overlap between VAE tiles in latent pixels (default: 8).
    /// Used only when --vae-tile-size is set.
    #[arg(long, default_value_t = 8)]
    pub vae_tile_overlap: usize,

    /// Skip the text-embedding disk cache for this run: recompute embeddings
    /// and neither read nor write `~/.cache/etch/embeddings`.
    #[arg(long)]
    pub no_cache: bool,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
pub enum DtypeArg {
    F32,
    Bf16,
    F16,
}

impl From<DtypeArg> for DType {
    fn from(d: DtypeArg) -> Self {
        match d {
            DtypeArg::F32 => DType::F32,
            DtypeArg::Bf16 => DType::BF16,
            DtypeArg::F16 => DType::F16,
        }
    }
}

#[derive(Debug, Clone, Copy, clap::ValueEnum, PartialEq, Eq, Default)]
pub enum Quantization {
    /// Q8_0 — ~12 GB, best quality
    #[default]
    Q8,
    /// Q4_K_S — ~7 GB, smaller but slightly lower quality
    Q4,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum, PartialEq, Eq, Default)]
pub enum SamplerType {
    /// Euler Ancestral — stochastic, fast, good all-rounder
    #[default]
    EulerA,
    /// Euler Ancestral + Karras sigma spacing
    EulerAKarras,
    /// DPM++ 2M Karras — smooth, great at 20–30 steps
    Dpm2mKarras,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum, PartialEq, Eq)]
pub enum Model {
    /// FLUX.1-schnell — 4 steps, fast, Apache 2.0 (~24 GB safetensors)
    Schnell,
    /// FLUX.1-dev — 50 steps, best quality, non-commercial (~24 GB safetensors)
    Dev,
    /// FLUX.1-schnell Q8_0 GGUF — 4 steps, ~12 GB
    SchnellGguf,
    /// FLUX.1-dev Q8_0 GGUF — 50 steps, ~12 GB, non-commercial
    DevGguf,
    /// John6666/the-araminta-experiment-fv5-sdxl — ~7 GB SDXL
    Araminta,
}

/// Collect warnings about flags that the selected model silently ignores.
/// Pure function so it can be unit-tested; `main` logs each returned line.
///
/// Flags with defaults can only be detected when set to a non-default value
/// (clap does not track explicitness here), so e.g. `--guidance-scale 7.5`
/// with a FLUX model passes silently — the value is ignored either way.
pub fn ignored_flag_warnings(args: &Args) -> Vec<String> {
    let mut w = Vec::new();
    let is_sdxl = args.model == Model::Araminta;
    let is_schnell = matches!(args.model, Model::Schnell | Model::SchnellGguf);

    if !is_sdxl {
        if args.lora.is_some() {
            w.push("--lora is SDXL-only and ignored by FLUX models".into());
        }
        if args.local_model.is_some() {
            w.push("--local-model is SDXL-only and ignored by FLUX models".into());
        }
        if !args.uncond_prompt.is_empty() {
            w.push("--uncond-prompt is SDXL-only and ignored by FLUX models".into());
        }
        if args.guidance_scale != 7.5 {
            w.push("--guidance-scale is SDXL-only and ignored by FLUX models (FLUX dev uses --flux-guidance)".into());
        }
        if args.scheduler != SamplerType::EulerA {
            w.push("--scheduler is SDXL-only and ignored by FLUX models".into());
        }
        if args.clip_skip != 1 {
            w.push("--clip-skip is SDXL-only and ignored by FLUX models".into());
        }
        if is_schnell && args.flux_guidance != 3.5 {
            w.push(
                "--flux-guidance is ignored: schnell is distilled and runs without guidance".into(),
            );
        }
    } else {
        if args.gguf.is_some() {
            w.push("--gguf is FLUX-only and ignored by SDXL".into());
        }
        if args.flux_guidance != 3.5 {
            w.push(
                "--flux-guidance is FLUX-only and ignored by SDXL (SDXL uses --guidance-scale)"
                    .into(),
            );
        }
        if args.quantization != Quantization::Q8 {
            w.push("--quantization applies to FLUX GGUF models only and is ignored by SDXL".into());
        }
        if !args.uncond_prompt.is_empty() && args.guidance_scale <= 1.0 {
            w.push("--uncond-prompt has no effect with --guidance-scale <= 1.0 (classifier-free guidance disabled)".into());
        }
    }
    w
}

/// Upper bound for `--seed-range` batch size: the range is materialized as a
/// Vec<u64>, so an unbounded range (e.g. 0-u64::MAX) would OOM before any
/// image is generated.
pub const MAX_BATCH_SEEDS: u64 = 100_000;

/// Upper bound for `--n-steps`. The SDXL Karras schedulers derive their sigma
/// schedule from TRAIN_STEPS=1000 discrete steps; beyond that the schedule
/// degenerates (step_ratio becomes 0). Also guards against typos.
pub const MAX_N_STEPS: usize = 1000;

pub fn parse_seed_range(s: &str) -> Result<Vec<u64>> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 2 {
        anyhow::bail!("seed-range must be in format START-END, e.g. 0-100");
    }
    let start: u64 = parts[0]
        .parse()
        .map_err(|_| anyhow::anyhow!("seed-range start must be a number"))?;
    let end: u64 = parts[1]
        .parse()
        .map_err(|_| anyhow::anyhow!("seed-range end must be a number"))?;
    if end < start {
        anyhow::bail!("seed-range end must be >= start");
    }
    // saturating: end - start + 1 overflows for start=0, end=u64::MAX
    let count = end.saturating_sub(start).saturating_add(1);
    anyhow::ensure!(
        count <= MAX_BATCH_SEEDS,
        "seed-range {s} contains {count} seeds, maximum is {MAX_BATCH_SEEDS}"
    );
    Ok((start..=end).collect())
}

/// Validate `--n-steps` early, before any model weights are loaded.
/// n_steps=0 would divide by zero in the SDXL sigma schedule.
pub fn validate_n_steps(n_steps: Option<usize>) -> Result<()> {
    if let Some(n) = n_steps {
        anyhow::ensure!(n >= 1, "--n-steps must be at least 1, got {n}");
        anyhow::ensure!(
            n <= MAX_N_STEPS,
            "--n-steps {n} exceeds maximum of {MAX_N_STEPS}"
        );
    }
    Ok(())
}

/// Cheap, model-independent argument checks, run before any weights load.
/// Model-specific checks (dimensions, tiling against the latent size) live in
/// each pipeline's `prepare`.
pub fn validate_args(args: &Args) -> Result<()> {
    if let Some(ref out) = args.output
        && let Some(ext) = std::path::Path::new(out)
            .extension()
            .and_then(|e| e.to_str())
    {
        // image::save_image only handles PNG and JPEG; anything else would
        // fail after a full generation run.
        let ext = ext.to_ascii_lowercase();
        anyhow::ensure!(
            matches!(ext.as_str(), "png" | "jpg" | "jpeg"),
            "--output extension must be png or jpeg, got '{ext}'"
        );
    }
    // Only dev models consume --flux-guidance; other models ignore it.
    if matches!(args.model, Model::Dev | Model::DevGguf) {
        let g = args.flux_guidance;
        anyhow::ensure!(
            g.is_finite() && (0.0..=100.0).contains(&g),
            "--flux-guidance must be a finite number in 0.0–100.0 (typical range 1.0–5.0), got {g}"
        );
    }
    // SDXL is the only consumer of these; validating here fails before a
    // model download instead of after it, and `inf` would otherwise reach the
    // CFG combine and produce a non-finite prediction.
    if matches!(args.model, Model::Araminta) {
        let g = args.guidance_scale;
        anyhow::ensure!(
            g.is_finite() && g > 0.0 && g <= 100.0,
            "--guidance-scale must be a finite number in 0.0–100.0 (typical range 5.0–10.0), got {g}"
        );
        let s = args.lora_scale;
        anyhow::ensure!(
            (0.0..=1.0).contains(&s),
            "--lora-scale must be in 0.0–1.0, got {s}"
        );
        let c = args.clip_skip;
        anyhow::ensure!(
            (1..=12).contains(&c),
            "--clip-skip must be in 1–12, got {c}"
        );
    }
    Ok(())
}

/// Validate image dimensions against the model's pixel granularity. Zero
/// passes `is_multiple_of` but would produce empty latents deep in the run.
pub fn validate_dimensions(height: usize, width: usize, multiple: usize) -> Result<()> {
    anyhow::ensure!(height > 0, "--height must be greater than 0, got {height}");
    anyhow::ensure!(width > 0, "--width must be greater than 0, got {width}");
    anyhow::ensure!(
        height.is_multiple_of(multiple),
        "--height must be a multiple of {multiple}, got {height}"
    );
    anyhow::ensure!(
        width.is_multiple_of(multiple),
        "--width must be a multiple of {multiple}, got {width}"
    );
    Ok(())
}

/// Validate VAE tiling against the latent dimensions, before any weights are
/// loaded. `tiled_decode` re-checks these invariants, but failing here avoids
/// wasting a full denoising run on a misconfiguration. `tile_size == 0`
/// disables tiling and skips all checks.
pub fn validate_vae_tiling(
    tile_size: usize,
    overlap: usize,
    latent_h: usize,
    latent_w: usize,
) -> Result<()> {
    if tile_size == 0 {
        return Ok(());
    }
    anyhow::ensure!(
        tile_size > overlap,
        "--vae-tile-size ({tile_size}) must be greater than --vae-tile-overlap ({overlap})"
    );
    anyhow::ensure!(
        tile_size <= latent_h && tile_size <= latent_w,
        "--vae-tile-size ({tile_size}) must fit within the latent ({latent_h}x{latent_w})"
    );
    Ok(())
}

pub fn output_for_seed(base: &Option<String>, seed: u64) -> String {
    match base {
        Some(path) => {
            let p = std::path::Path::new(path);
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("png");
            let dir = p
                .parent()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty());
            match dir {
                Some(d) => format!("{d}/{stem}-{seed}.{ext}"),
                None => format!("{stem}-{seed}.{ext}"),
            }
        }
        None => {
            let n: u32 = rand::random();
            format!("out/out-{seed}-{n}.png")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn args_from(extra: &[&str]) -> Args {
        let mut argv = vec!["etch"];
        argv.extend_from_slice(extra);
        Args::parse_from(argv)
    }

    fn warnings(extra: &[&str]) -> Vec<String> {
        ignored_flag_warnings(&args_from(extra))
    }

    #[test]
    fn flux_defaults_produce_no_warnings() {
        assert!(warnings(&["--model", "schnell"]).is_empty());
        assert!(warnings(&["--model", "dev", "--flux-guidance", "2.0"]).is_empty());
    }

    #[test]
    fn sdxl_defaults_produce_no_warnings() {
        assert!(warnings(&["--model", "araminta"]).is_empty());
        assert!(
            warnings(&[
                "--model",
                "araminta",
                "--uncond-prompt",
                "blurry",
                "--guidance-scale",
                "7.5"
            ])
            .is_empty()
        );
    }

    #[test]
    fn sdxl_only_flags_warn_on_flux() {
        let w = warnings(&[
            "--model",
            "schnell",
            "--lora",
            "style.safetensors",
            "--scheduler",
            "dpm2m-karras",
            "--clip-skip",
            "2",
        ]);
        assert_eq!(w.len(), 3, "{w:?}");
        assert!(w[0].contains("--lora"));
        assert!(w[1].contains("--scheduler"));
        assert!(w[2].contains("--clip-skip"));
    }

    #[test]
    fn flux_only_flags_warn_on_sdxl() {
        let w = warnings(&[
            "--model",
            "araminta",
            "--gguf",
            "flux.gguf",
            "--flux-guidance",
            "2.0",
        ]);
        assert_eq!(w.len(), 2, "{w:?}");
        assert!(w.iter().any(|m| m.contains("--gguf")));
        assert!(w.iter().any(|m| m.contains("--flux-guidance")));
        // --sequential-te applies to both pipelines, so it must not warn.
        let w = warnings(&["--model", "araminta", "--sequential-te"]);
        assert!(w.is_empty(), "{w:?}");
    }

    #[test]
    fn schnell_warns_on_flux_guidance() {
        let w = warnings(&["--model", "schnell", "--flux-guidance", "2.0"]);
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("distilled"));
    }

    #[test]
    fn seed_range_parses_inclusive() {
        assert_eq!(parse_seed_range("3-5").expect("valid range"), vec![3, 4, 5]);
        assert_eq!(parse_seed_range("7-7").expect("single seed"), vec![7]);
    }

    #[test]
    fn seed_range_rejects_bad_input() {
        assert!(parse_seed_range("5").is_err());
        assert!(parse_seed_range("1-2-3").is_err());
        assert!(parse_seed_range("a-b").is_err());
        assert!(parse_seed_range("5-3").is_err());
    }

    #[test]
    fn seed_range_rejects_oversized_batches() {
        // u64::MAX - 0 + 1 would overflow a naive count; saturating math must
        // catch it and error instead of OOM-collecting the range.
        let err =
            parse_seed_range("0-18446744073709551615").expect_err("huge range must be rejected");
        assert!(err.to_string().contains("maximum"), "{err}");
        let over = format!("0-{}", MAX_BATCH_SEEDS); // MAX_BATCH_SEEDS + 1 seeds
        assert!(parse_seed_range(&over).is_err());
        let ok = format!("0-{}", MAX_BATCH_SEEDS - 1); // exactly the limit
        assert_eq!(
            parse_seed_range(&ok)
                .expect("limit must be inclusive")
                .len() as u64,
            MAX_BATCH_SEEDS
        );
    }

    #[test]
    fn n_steps_validation() {
        assert!(validate_n_steps(None).is_ok());
        assert!(validate_n_steps(Some(1)).is_ok());
        assert!(validate_n_steps(Some(20)).is_ok());
        assert!(validate_n_steps(Some(MAX_N_STEPS)).is_ok());
        let zero = validate_n_steps(Some(0)).expect_err("0 must be rejected");
        assert!(zero.to_string().contains("at least 1"), "{zero}");
        assert!(validate_n_steps(Some(MAX_N_STEPS + 1)).is_err());
    }

    #[test]
    fn uncond_prompt_without_cfg_warns() {
        let w = warnings(&[
            "--model",
            "araminta",
            "--uncond-prompt",
            "blurry",
            "--guidance-scale",
            "1.0",
        ]);
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("classifier-free guidance disabled"));
    }

    #[test]
    fn output_extension_validation() {
        assert!(validate_args(&args_from(&["--output", "out/a.png"])).is_ok());
        assert!(validate_args(&args_from(&["--output", "out/a.JPG"])).is_ok());
        // No extension: output_for_seed defaults to .png.
        assert!(validate_args(&args_from(&["--output", "out/a"])).is_ok());
        let err = validate_args(&args_from(&["--output", "out/a.webp"]))
            .expect_err("webp must be rejected");
        assert!(err.to_string().contains("png or jpeg"), "{err}");
        let err = validate_args(&args_from(&["--output", "out/a."]))
            .expect_err("empty extension must be rejected");
        assert!(err.to_string().contains("png or jpeg"), "{err}");
    }

    #[test]
    fn flux_guidance_validation() {
        // In-range and boundary values pass.
        for g in ["0.0", "3.5", "100.0"] {
            let a = args_from(&["--model", "dev", "--flux-guidance", g]);
            assert!(validate_args(&a).is_ok(), "guidance {g} must be accepted");
        }
        // Note: clap itself rejects hyphen-leading values like "-1.0"
        // before validation runs; "1e400" parses to +inf and exercises the
        // finiteness check.
        for g in ["NaN", "inf", "1e400", "100.1"] {
            let a = args_from(&["--model", "dev", "--flux-guidance", g]);
            assert!(
                validate_args(&a).is_err(),
                "guidance {g} must be rejected for dev"
            );
        }
        // Models that ignore --flux-guidance are not constrained by it.
        let a = args_from(&["--model", "schnell", "--flux-guidance", "NaN"]);
        assert!(validate_args(&a).is_ok());
    }

    #[test]
    fn sdxl_flag_bounds_validation() {
        // Defaults and boundary values pass.
        for extra in [&[][..], &["--guidance-scale", "100.0"][..]] {
            let mut argv = vec!["--model", "araminta"];
            argv.extend_from_slice(extra);
            let a = args_from(&argv);
            assert!(validate_args(&a).is_ok(), "argv {argv:?} must pass");
        }
        for (flag, value) in [
            ("--guidance-scale", "inf"),
            ("--guidance-scale", "NaN"),
            ("--guidance-scale", "100.1"),
            ("--lora-scale", "1.5"),
            ("--clip-skip", "0"),
            ("--clip-skip", "13"),
        ] {
            let a = args_from(&["--model", "araminta", flag, value]);
            let err = validate_args(&a).expect_err(&format!("{flag} {value} must be rejected"));
            assert!(err.to_string().contains(flag), "{err}");
        }
        // FLUX models ignore these flags, so they are not constrained by them.
        let a = args_from(&["--model", "schnell", "--guidance-scale", "inf"]);
        assert!(validate_args(&a).is_ok());
    }

    #[test]
    fn no_cache_flag_is_off_by_default() {
        assert!(!args_from(&[]).no_cache);
        assert!(args_from(&["--no-cache"]).no_cache);
    }

    #[test]
    fn dimension_validation() {
        assert!(validate_dimensions(768, 1360, 16).is_ok());
        assert!(validate_dimensions(768, 1024, 8).is_ok());
        let zero = validate_dimensions(0, 1360, 16).expect_err("zero height must fail");
        assert!(zero.to_string().contains("--height"), "{zero}");
        let bad = validate_dimensions(770, 1024, 8).expect_err("non-multiple must fail");
        assert!(bad.to_string().contains("multiple of 8"), "{bad}");
    }

    #[test]
    fn vae_tiling_validation() {
        // Disabled tiling skips all checks.
        assert!(validate_vae_tiling(0, 8, 96, 96).is_ok());
        assert!(validate_vae_tiling(0, 999, 96, 96).is_ok());
        assert!(validate_vae_tiling(64, 8, 96, 96).is_ok());
        let overlap = validate_vae_tiling(8, 8, 96, 96).expect_err("overlap >= tile must fail");
        assert!(overlap.to_string().contains("greater than"), "{overlap}");
        let fit = validate_vae_tiling(128, 8, 96, 96).expect_err("oversized tile must fail");
        assert!(fit.to_string().contains("fit within"), "{fit}");
        // Tiling is checked against the latent (pixels/8), not the image size.
        assert!(validate_vae_tiling(128, 8, 96, 96).is_err());
        assert!(validate_vae_tiling(128, 8, 128, 128).is_ok());
    }

    /// Render every accepted long flag with its defaults and enumerated values.
    /// Kept separate so the pin test and the temporary dump share one source.
    fn cli_surface_lines(cmd: clap::Command) -> Vec<String> {
        let mut lines: Vec<String> = cmd
            .get_arguments()
            .filter(|arg| !matches!(arg.get_id().as_str(), "help" | "version"))
            .filter_map(|arg| {
                let long = arg.get_long()?;
                let defaults: Vec<String> = arg
                    .get_default_values()
                    .iter()
                    .map(|v| v.to_string_lossy().into_owned())
                    .collect();
                let values: Vec<String> = arg
                    .get_possible_values()
                    .iter()
                    .map(|v| v.get_name().to_string())
                    .collect();
                Some(format!(
                    "--{long} default=[{}] values=[{}]",
                    defaults.join(","),
                    values.join(",")
                ))
            })
            .collect();
        lines.sort();
        lines
    }

    /// Pins the accepted long flags, their defaults and enumerated values.
    ///
    /// `cli/spec.md` promises that flag names, defaults and enum values are a
    /// breaking contract. This pin makes that promise testable: any drift fails
    /// here instead of reaching a user script.
    #[test]
    fn cli_surface_is_pinned() {
        use clap::CommandFactory;
        let actual = cli_surface_lines(Args::command());
        let pinned: Vec<String> = PINNED_CLI_SURFACE.iter().map(|s| s.to_string()).collect();
        if actual == pinned {
            return;
        }
        let added: Vec<&String> = actual.iter().filter(|l| !pinned.contains(l)).collect();
        let removed: Vec<&String> = pinned.iter().filter(|l| !actual.contains(l)).collect();
        panic!(
            "CLI surface drifted.\n\
             If intended: update openspec/specs/cli/spec.md and PINNED_CLI_SURFACE.\n\
             added: {added:?}\n\
             removed: {removed:?}"
        );
    }

    /// Every accepted long flag with its defaults and enumerated values, sorted.
    /// Regenerate deliberately from the panic output of `cli_surface_is_pinned`.
    static PINNED_CLI_SURFACE: &[&str] = &[
        "--clip-skip default=[1] values=[]",
        "--cpu default=[] values=[true,false]",
        "--dtype default=[] values=[f32,bf16,f16]",
        "--flux-guidance default=[3.5] values=[]",
        "--gguf default=[] values=[]",
        "--guidance-scale default=[7.5] values=[]",
        "--height default=[] values=[]",
        "--local-model default=[] values=[]",
        "--lora default=[] values=[]",
        "--lora-scale default=[1] values=[]",
        "--model default=[schnell] values=[schnell,dev,schnell-gguf,dev-gguf,araminta]",
        "--n-steps default=[] values=[]",
        "--no-cache default=[] values=[true,false]",
        "--output default=[] values=[]",
        "--prompt default=[A rusty robot walking on a beach] values=[]",
        "--quantization default=[q8] values=[q8,q4]",
        "--scheduler default=[euler-a] values=[euler-a,euler-a-karras,dpm2m-karras]",
        "--seed default=[] values=[]",
        "--seed-range default=[] values=[]",
        "--sequential-te default=[] values=[true,false]",
        "--uncond-prompt default=[] values=[]",
        "--vae-cpu default=[] values=[true,false]",
        "--vae-tile-overlap default=[8] values=[]",
        "--vae-tile-size default=[0] values=[]",
        "--verbose default=[] values=[true,false]",
        "--width default=[] values=[]",
    ];
}
