//! Resolved run manifest: effective configuration, canonical names and weight
//! provenance written with every `log.jsonl` entry.
//!
//! The top-level log fields stay backward compatible; the manifest is the
//! additive, versioned record that makes a run reproducible beyond its seed.

use crate::cli::{Args, Model};
use crate::pipeline::PreparedDescription;
use candle_core::Device;
use clap::ValueEnum;

/// Version of the manifest/log schema. Increment when an existing field
/// changes meaning or type; additive fields do not require a bump.
pub const LOG_SCHEMA_VERSION: u32 = 2;

/// Versioned name of the host-side deterministic noise algorithm. Recorded in
/// the manifest so images can be attributed to the generator that made them
/// if it ever changes; it is deliberately not mixed into any seed or key.
pub const NOISE_ALGORITHM: &str = "host-std-rand08-chacha12-v1";

/// Provenance of one file loaded while preparing the pipeline.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct WeightSource {
    pub role: String,
    pub file: String,
    /// Hub repository, when the file came from (or was resolved through) the
    /// HuggingFace cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// Snapshot commit recorded by hf-hub for that cached file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Filesystem path for local inputs (`--gguf`, `--local-model`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_path: Option<String>,
}

pub(crate) fn value_name<T: ValueEnum>(value: &T) -> String {
    value
        .to_possible_value()
        .map(|v| v.get_name().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

/// The resolved configuration of one run, shared by every seed's log entry.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RunManifest {
    pub schema_version: u32,
    pub etch_version: String,
    pub noise_algorithm: String,
    pub model: String,
    pub steps: usize,
    pub height: usize,
    pub width: usize,
    pub dtype: String,
    /// Device selected by `device::pick_device` (before per-stage overrides
    /// such as GGUF's CPU DiT — this names the selection, not a stage).
    pub selected_device: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flux_guidance: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_skip: Option<usize>,
    pub vae_tile_size: usize,
    pub vae_tile_overlap: usize,
    pub vae_cpu: bool,
    pub sequential_te: bool,
    pub seed_source: String,
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncond_prompt: Option<String>,
    pub weights: Vec<WeightSource>,
}

impl RunManifest {
    /// Build the manifest after defaults and model-specific overrides (GGUF
    /// dtype) have been resolved by the pipeline.
    pub fn build(
        args: &Args,
        description: &PreparedDescription,
        device: &Device,
        seed_source: &str,
    ) -> Self {
        let is_sdxl = args.model == Model::Araminta;
        let is_dev = matches!(args.model, Model::Dev | Model::DevGguf);
        RunManifest {
            schema_version: LOG_SCHEMA_VERSION,
            etch_version: env!("CARGO_PKG_VERSION").to_string(),
            noise_algorithm: NOISE_ALGORITHM.to_string(),
            model: value_name(&args.model),
            steps: description.steps,
            height: description.height,
            width: description.width,
            dtype: format!("{:?}", description.dtype).to_lowercase(),
            selected_device: format!("{device:?}"),
            scheduler: is_sdxl.then(|| value_name(&args.scheduler)),
            guidance_scale: is_sdxl.then_some(args.guidance_scale),
            flux_guidance: is_dev.then_some(args.flux_guidance),
            // Everything below comes from the prepared pipeline: only it knows
            // which values were actually used (Hub GGUF quantization, LoRA
            // weight provenance, effective LoRA scale / clip skip).
            quantization: description.quantization.clone(),
            lora_scale: description.lora_scale,
            clip_skip: description.clip_skip,
            vae_tile_size: args.vae_tile_size,
            vae_tile_overlap: args.vae_tile_overlap,
            vae_cpu: args.vae_cpu,
            sequential_te: args.sequential_te,
            seed_source: seed_source.to_string(),
            prompt: args.prompt.clone(),
            uncond_prompt: (is_sdxl && !args.uncond_prompt.is_empty())
                .then(|| args.uncond_prompt.clone()),
            weights: description.weights.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::PreparedDescription;
    use candle_core::{DType, Device};
    use clap::Parser;

    fn description() -> PreparedDescription {
        PreparedDescription {
            height: 768,
            width: 1024,
            steps: 20,
            dtype: DType::F32,
            quantization: Some("q8".into()),
            lora_scale: Some(0.75),
            clip_skip: Some(2),
            weights: vec![WeightSource {
                role: "vae".into(),
                file: "ae.safetensors".into(),
                repo: Some("org/model".into()),
                revision: Some("abc123".into()),
                local_path: None,
            }],
        }
    }

    #[test]
    fn manifest_has_canonical_names_effective_values_and_provenance() {
        let args = Args::parse_from(["etch", "--model", "araminta", "--prompt", "a cat"]);
        let m = RunManifest::build(&args, &description(), &Device::Cpu, "explicit");
        assert_eq!(m.schema_version, 2);
        assert_eq!(m.model, "araminta");
        assert_eq!(m.scheduler.as_deref(), Some("euler-a"));
        assert_eq!(m.steps, 20, "effective steps, not a requested Option");
        assert_eq!(m.height, 768);
        assert_eq!(m.width, 1024);
        assert_eq!(m.dtype, "f32");
        assert_eq!(m.noise_algorithm, NOISE_ALGORITHM);
        assert_eq!(m.quantization.as_deref(), Some("q8"));
        assert_eq!(m.lora_scale, Some(0.75));
        assert_eq!(m.clip_skip, Some(2));
        assert_eq!(m.selected_device, "Cpu");
        assert_eq!(m.weights[0].revision.as_deref(), Some("abc123"));
        let v = serde_json::to_value(&m).expect("serialize manifest");
        assert_eq!(v["weights"][0]["repo"], "org/model");
        assert_eq!(v["schema_version"], 2);
    }

    #[test]
    fn manifest_uses_canonical_kebab_model_names_and_is_deterministic() {
        let args = Args::parse_from(["etch", "--model", "dev-gguf", "--prompt", "x"]);
        let a = RunManifest::build(&args, &description(), &Device::Cpu, "auto");
        let b = RunManifest::build(&args, &description(), &Device::Cpu, "auto");
        assert_eq!(a.model, "dev-gguf");
        assert_eq!(a.quantization.as_deref(), Some("q8"));
        assert_eq!(
            serde_json::to_string(&a).expect("json a"),
            serde_json::to_string(&b).expect("json b"),
            "identical resolved runs must have identical manifests"
        );
    }

    #[test]
    fn log_entry_is_schema_v2_with_manifest_and_effective_steps() {
        let dir = std::env::temp_dir().join(format!(
            "etch-manifest-log-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let out = dir.join("out.png");
        let out_str = out.to_str().expect("utf8 path");
        let args = Args::parse_from(["etch", "--model", "schnell", "--prompt", "a cat"]);
        let desc = PreparedDescription {
            height: 768,
            width: 1360,
            steps: 4,
            dtype: DType::F32,
            quantization: None,
            lora_scale: None,
            clip_skip: None,
            weights: Vec::new(),
        };
        let manifest = RunManifest::build(&args, &desc, &Device::Cpu, "auto");
        crate::logger::write_log_entry(out_str, &manifest, 7, 1.5).expect("write log");
        let line = std::fs::read_to_string(dir.join("log.jsonl")).expect("read log");
        let v: serde_json::Value = serde_json::from_str(line.trim()).expect("parse log line");
        assert_eq!(v["schema_version"], 2);
        assert_eq!(v["steps"], 4, "default steps must be resolved, not null");
        assert_eq!(v["manifest"]["steps"], 4);
        assert_eq!(v["manifest"]["model"], "schnell");
        assert_eq!(v["manifest"]["noise_algorithm"], NOISE_ALGORITHM);
        assert_eq!(v["prompt"], "a cat");
        assert_eq!(v["seed"], 7);
        assert_eq!(v["status"], "ok");
        std::fs::remove_dir_all(&dir).ok();
    }
}
