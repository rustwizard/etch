use crate::cache::{CacheKey, EmbeddingCache};
use crate::cli::{Args, SamplerType};
use crate::manifest::WeightSource;
use crate::pipeline::{GenerateRequest, Pipeline, PreparedDescription, PreparedPipeline};
use crate::schedulers::{
    Dpm2mKarrasScheduler, EulerAScheduler, KarrasEulerAScheduler, StepScheduler,
};
use crate::{image, lora};
use anyhow::{Error as E, Result};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::stable_diffusion::{self, unet_2d};
use std::collections::HashMap;
use tokenizers::Tokenizer;
use tracing::info;

/// Build the embedding cache key. Called only when the cache is enabled: the
/// LoRA and `--local-model` digests hash entire weight files, which would be
/// pure overhead on a `--no-cache` run.
fn embedding_cache_key_parts(
    args: &Args,
    dtype: DType,
    use_guide_scale: bool,
    remote_identities: &[String],
) -> Result<Vec<String>> {
    // Embeddings depend on the LoRA file contents, not just its path: a
    // file replaced at the same path must not reuse stale embeddings.
    let lora_key = if let Some(p) = &args.lora {
        let digest = crate::cache::file_digest(std::path::Path::new(p))
            .map_err(|e| E::msg(format!("failed to hash LoRA file {p}: {e}")))?;
        Some(format!("{digest}-{}", args.lora_scale))
    } else {
        None
    };
    // Embeddings depend on the tokenizer and text encoder files inside a
    // local model directory, not on the directory path: hash exactly the
    // files that feed the embeddings so replacing any of them (at the
    // same path) invalidates the cache. UNet/VAE weights do not affect
    // embeddings and are deliberately excluded.
    let local_key = if let Some(dir) = &args.local_model {
        const EMBEDDING_FILES: [&str; 4] = [
            "tokenizer/tokenizer.json",
            "tokenizer_2/tokenizer.json",
            "text_encoder/model.safetensors",
            "text_encoder_2/model.safetensors",
        ];
        let mut digests = Vec::with_capacity(EMBEDDING_FILES.len());
        for rel in EMBEDDING_FILES {
            let path = std::path::Path::new(dir).join(rel);
            let digest = crate::cache::file_digest(&path)
                .map_err(|e| E::msg(format!("failed to hash {rel} in --local-model: {e}")))?;
            digests.push(digest);
        }
        Some(digests.join("-"))
    } else {
        None
    };
    let clip_skip_key = if args.clip_skip > 1 {
        Some(format!("cs{}", args.clip_skip))
    } else {
        None
    };
    // Embeddings differ by CFG batch layout (uncond+cond vs cond-only) and by
    // compute dtype; both must be part of the key or cached tensors from a
    // different configuration collide (e.g. batch-1 emb fed to a batch-2 run).
    let cfg_key = if use_guide_scale { "cfg2" } else { "cfg1" };
    let dtype_key = format!("{dtype:?}");
    // Deliberately no FLUX encoding-version parts here: the FLUX CLIP bump
    // must not invalidate SDXL entries.
    let mut parts: Vec<String> = vec![
        "sdxl".to_string(),
        args.prompt.clone(),
        args.uncond_prompt.clone(),
        cfg_key.to_string(),
        dtype_key,
    ];
    if let Some(lk) = local_key {
        parts.push(lk);
    }
    if let Some(lk) = lora_key {
        parts.push(lk);
    }
    if let Some(cs) = clip_skip_key {
        parts.push(cs);
    }
    parts.extend(remote_identities.iter().cloned());
    Ok(parts)
}

/// Build the embedding cache key. Called only when the cache is enabled: the
/// LoRA and `--local-model` digests hash entire weight files, which would be
/// pure overhead on a `--no-cache` run.
fn embedding_cache_key(
    args: &Args,
    dtype: DType,
    use_guide_scale: bool,
    remote_identities: &[String],
) -> Result<CacheKey> {
    let parts = embedding_cache_key_parts(args, dtype, use_guide_scale, remote_identities)?;
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    Ok(CacheKey::from_parts(&refs))
}

/// Identity parts for the SDXL embedding cache key: the Hub snapshot
/// revisions of both tokenizers and both text encoders, in a fixed order.
fn remote_encoder_identities(
    tokenizer_1: &std::path::Path,
    tokenizer_2: &std::path::Path,
    text_encoder_1: &std::path::Path,
    text_encoder_2: &std::path::Path,
) -> Vec<String> {
    vec![
        crate::hub::cache_identity(tokenizer_1),
        crate::hub::cache_identity(tokenizer_2),
        crate::hub::cache_identity(text_encoder_1),
        crate::hub::cache_identity(text_encoder_2),
    ]
}

use super::clip::{ClipEmbedCtx, sdxl_clip_emb};
use super::config;

/// Everything loaded once by `prepare` and reused by every `generate` call.
struct SdxlPrepared {
    height: usize,
    width: usize,
    n_steps: usize,
    vae_tile_size: usize,
    vae_tile_overlap: usize,
    guidance_scale: f64,
    use_guide_scale: bool,
    scheduler_type: SamplerType,
    device: Device,
    dtype: DType,
    vae_device: Device,
    vae_scale: f64,
    lora_scale: f64,
    clip_skip: usize,
    text_embeddings: Tensor,
    unet: unet_2d::UNet2DConditionModel,
    vae: stable_diffusion::vae::AutoEncoderKL,
    weights: Vec<WeightSource>,
}

/// Unprepared SDXL builder; `prepare` consumes it and returns a prepared
/// pipeline, so the compiler prevents generating with unloaded weights.
pub struct SdxlPipeline;

impl Pipeline for SdxlPipeline {
    fn prepare(
        self: Box<Self>,
        args: &Args,
        device: &Device,
        dtype: DType,
    ) -> Result<Box<dyn PreparedPipeline>> {
        Ok(Box::new(prepare_sdxl(args, device, dtype)?))
    }
}

impl PreparedPipeline for SdxlPrepared {
    fn generate(&self, request: &GenerateRequest) -> Result<()> {
        generate_sdxl(self, request)
    }

    fn description(&self) -> PreparedDescription {
        PreparedDescription {
            height: self.height,
            width: self.width,
            steps: self.n_steps,
            dtype: self.dtype,
            quantization: None,
            lora_scale: Some(self.lora_scale),
            clip_skip: Some(self.clip_skip),
            weights: self.weights.clone(),
        }
    }
}

fn prepare_sdxl(args: &Args, device: &Device, dtype: DType) -> Result<SdxlPrepared> {
    let height = args.height.unwrap_or(768);
    let width = args.width.unwrap_or(1024);
    crate::cli::validate_dimensions(height, width, 8)?;
    // The VAE latent is pixels/8; tiling misconfiguration must fail here,
    // not after the whole denoising run.
    crate::cli::validate_vae_tiling(
        args.vae_tile_size,
        args.vae_tile_overlap,
        height / 8,
        width / 8,
    )?;
    let n_steps = args.n_steps.unwrap_or(20);
    // Guidance, LoRA-scale and clip-skip bounds were already validated by
    // cli::validate_args before any weights load; the resolved values are
    // stored on the prepared pipeline and never re-read from Args.
    let guidance_scale = args.guidance_scale;
    let use_guide_scale = guidance_scale > 1.0;

    crate::signals::check("prepare")?;
    let api = crate::hub::client()?;

    // Resolve a model-relative path: local dir or HuggingFace
    let model_repo_id = "John6666/the-araminta-experiment-fv5-sdxl";
    let model_file = {
        let local = args.local_model.clone();
        let repo = api.repo(hf_hub::Repo::model(model_repo_id.to_string()));
        move |rel: &str| -> Result<std::path::PathBuf> {
            match &local {
                Some(dir) => Ok(std::path::PathBuf::from(dir).join(rel)),
                None => crate::hub::fetch(model_repo_id, &repo, rel),
            }
        }
    };

    let sd_config = stable_diffusion::StableDiffusionConfig::sdxl(None, Some(height), Some(width));

    // Resolve tokenizer and text-encoder files up front: their identity is
    // part of the embedding cache key, and the same paths are reused for
    // loading and provenance.
    let mut weights: Vec<WeightSource> = Vec::new();
    let is_local = args.local_model.is_some();
    let model_repo_opt = (!is_local).then_some(model_repo_id);

    // Tokenizer 1: from local dir or CLIP HF repo
    let tok1_path = match &args.local_model {
        Some(dir) => std::path::PathBuf::from(dir).join("tokenizer/tokenizer.json"),
        None => {
            let repo_id = "openai/clip-vit-large-patch14";
            let repo = api.model(repo_id.to_string());
            let (path, source) = crate::signals::stage("tokenizer 1", || {
                crate::hub::fetch_source("tokenizer_1", repo_id, &repo, "tokenizer.json")
            })?;
            weights.push(source);
            path
        }
    };
    if is_local {
        weights.push(crate::hub::source_for_path(
            "tokenizer_1",
            None,
            "tokenizer.json",
            &tok1_path,
        ));
    }

    // Tokenizer 2: from local dir or OpenCLIP HF repo
    let tok2_path = match &args.local_model {
        Some(dir) => std::path::PathBuf::from(dir).join("tokenizer_2/tokenizer.json"),
        None => {
            let repo_id = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k";
            let repo = api.model(repo_id.to_string());
            let (path, source) = crate::signals::stage("tokenizer 2", || {
                crate::hub::fetch_source("tokenizer_2", repo_id, &repo, "tokenizer.json")
            })?;
            weights.push(source);
            path
        }
    };
    if is_local {
        weights.push(crate::hub::source_for_path(
            "tokenizer_2",
            None,
            "tokenizer_2/tokenizer.json",
            &tok2_path,
        ));
    }

    let te1_path = crate::signals::stage("text encoder 1 files", || {
        model_file("text_encoder/model.safetensors")
    })?;
    weights.push(crate::hub::source_for_path(
        "text_encoder_1",
        model_repo_opt,
        "text_encoder/model.safetensors",
        &te1_path,
    ));
    let te2_path = crate::signals::stage("text encoder 2 files", || {
        model_file("text_encoder_2/model.safetensors")
    })?;
    weights.push(crate::hub::source_for_path(
        "text_encoder_2",
        model_repo_opt,
        "text_encoder_2/model.safetensors",
        &te2_path,
    ));
    // For the default (remote) model the resolved snapshot revisions of the
    // tokenizers and text encoders are part of the embedding cache key. Local
    // models already contribute content digests via `local_key`.
    let remote_identities: Vec<String> = if is_local {
        Vec::new()
    } else {
        remote_encoder_identities(&tok1_path, &tok2_path, &te1_path, &te2_path)
    };

    let tok1 = crate::signals::stage("tokenizer 1 load", || {
        Tokenizer::from_file(&tok1_path).map_err(E::msg)
    })?;
    let tok2 = crate::signals::stage("tokenizer 2 load", || {
        Tokenizer::from_file(&tok2_path).map_err(E::msg)
    })?;

    // Load LoRA weights once; shared across UNet and both text encoders.
    let lora_map: Option<std::sync::Arc<HashMap<String, Tensor>>> = if let Some(p) = &args.lora {
        // The adapter is part of the effective run: record its path alongside
        // the LoRA scale/clip skip in the manifest so runs differ visibly.
        weights.push(crate::hub::source_for_path(
            "lora",
            None,
            p,
            std::path::Path::new(p),
        ));
        crate::signals::check("LoRA load")?;
        info!("Loading LoRA: {p} (scale {})", args.lora_scale);
        let map = candle_core::safetensors::load(p, &Device::Cpu)?;
        crate::signals::check("LoRA loaded")?;
        anyhow::ensure!(
            map.keys().any(|k| k.ends_with(".lora_down.weight")),
            "{p}: no LoRA keys found (expected keys ending in .lora_down.weight) — is this a valid LoRA file?"
        );
        Some(std::sync::Arc::new(map))
    } else {
        None
    };

    // Build embeddings from both encoders and cat along hidden dim
    let text_embeddings = {
        let cache = if args.no_cache {
            info!("Embedding cache disabled by --no-cache");
            None
        } else {
            match EmbeddingCache::default_dir() {
                Some(dir) => Some(EmbeddingCache::new(dir)),
                None => {
                    tracing::warn!("Embedding cache disabled: cannot determine the home directory");
                    None
                }
            }
        };
        let cache_key = if cache.is_some() {
            Some(embedding_cache_key(
                args,
                dtype,
                use_guide_scale,
                &remote_identities,
            )?)
        } else {
            None
        };

        // A missing entry is a silent miss; an unreadable or incomplete entry
        // gets a warning with the reason and is recomputed (and overwritten).
        let cached = match (&cache, &cache_key) {
            (Some(cache), Some(key)) => match cache.get(key, &["emb1", "emb2"], device) {
                Ok(cached) => cached,
                Err(e) => {
                    tracing::warn!("Ignoring unreadable embedding cache, recomputing: {e:#}");
                    None
                }
            },
            _ => None,
        };
        let (emb1, emb2) = if let Some(mut cached) = cached {
            info!("Using cached embeddings for prompt");
            (
                cached.remove("emb1").expect("emb1 in cache"),
                cached.remove("emb2").expect("emb2 in cache"),
            )
        } else {
            let ctx = ClipEmbedCtx {
                prompt: &args.prompt,
                uncond_prompt: &args.uncond_prompt,
                clip_skip: args.clip_skip,
                device,
                dtype,
                use_guide_scale,
            };
            let clip2_config = sd_config
                .clip2
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("SDXL config missing clip2"))?;
            // Load and encode the two encoders — in parallel by default,
            // sequentially with --sequential-te to bound peak memory. Their
            // paths were already resolved above (and are part of the key).
            let lora1 = lora_map
                .as_ref()
                .map(|m| (m.as_ref(), "lora_te1_", args.lora_scale));
            let lora2 = lora_map
                .as_ref()
                .map(|m| (m.as_ref(), "lora_te2_", args.lora_scale));
            let load_te1 = || -> Result<Tensor> {
                crate::signals::check("SDXL text encoder")?;
                crate::hub::log_model_size(&te1_path, "CLIP-1 (ViT-L/14)");
                sdxl_clip_emb(&ctx, &tok1, te1_path, &sd_config.clip, lora1)
            };
            let load_te2 = || -> Result<Tensor> {
                crate::signals::check("SDXL text encoder")?;
                crate::hub::log_model_size(&te2_path, "CLIP-2 (ViT-bigG)");
                sdxl_clip_emb(&ctx, &tok2, te2_path, clip2_config, lora2)
            };
            let (emb1, emb2) = if args.sequential_te {
                (load_te1()?, load_te2()?)
            } else {
                // CLIP-1 and CLIP-2 are independent — load and encode in
                // parallel (same scoped-thread pattern as FLUX).
                std::thread::scope(|s| {
                    let h1 = s.spawn(load_te1);
                    let h2 = s.spawn(load_te2);
                    let emb1 = h1
                        .join()
                        .map_err(|e| anyhow::anyhow!("CLIP-1 thread panicked: {e:?}"))??;
                    let emb2 = h2
                        .join()
                        .map_err(|e| anyhow::anyhow!("CLIP-2 thread panicked: {e:?}"))??;
                    Ok::<_, anyhow::Error>((emb1, emb2))
                })?
            };

            let mut save_map = HashMap::new();
            save_map.insert("emb1".to_string(), emb1.to_device(&Device::Cpu)?);
            save_map.insert("emb2".to_string(), emb2.to_device(&Device::Cpu)?);
            if let Some((cache, key)) = cache.as_ref().zip(cache_key.as_ref())
                && let Err(e) = cache.set(key, &save_map)
            {
                tracing::warn!("Failed to save embedding cache: {e}");
            }
            (emb1, emb2)
        };
        // [batch, 77, 768] ++ [batch, 77, 1280] → [batch, 77, 2048]
        Tensor::cat(&[emb1, emb2], D::Minus1)?
    };
    info!("Text embeddings: {:?}", text_embeddings.shape());
    crate::signals::check("UNet load")?;

    let unet = {
        // Architecture comes from the model's own diffusers config, for both
        // the LoRA and the plain path — a hardcoded SDXL-base layout would
        // silently mis-build any local model with a different UNet.
        let unet_cfg_path = crate::signals::stage("UNet files", || model_file("unet/config.json"))?;
        weights.push(crate::hub::source_for_path(
            "unet_config",
            model_repo_opt,
            "unet/config.json",
            &unet_cfg_path,
        ));
        let unet_cfg = config::load_unet_config(&unet_cfg_path)?;
        let unet_weights = crate::signals::stage("UNet files", || {
            model_file("unet/diffusion_pytorch_model.safetensors")
        })?;
        weights.push(crate::hub::source_for_path(
            "unet_weights",
            model_repo_opt,
            "unet/diffusion_pytorch_model.safetensors",
            &unet_weights,
        ));
        crate::hub::log_model_size(&unet_weights, "UNet");
        let build = |vb: VarBuilder| {
            unet_2d::UNet2DConditionModel::new(
                vb,
                unet_cfg.in_channels,
                unet_cfg.out_channels,
                false,
                unet_cfg.config.clone(),
            )
        };
        if let Some(lora) = &lora_map {
            // Merge LoRA lazily per weight through a custom backend: the full
            // UNet is never materialized on the CPU (that double copy was the
            // memory peak of prepare), and the base file is streamed tensor by
            // tensor instead of mmaped — an mmap would keep every touched page
            // resident in RSS, defeating the whole point. Each layer is read
            // with a positional read, merged on the CPU if planned, and moved
            // straight to the device.
            let (backend, applied) = lora::LazyLoraBackend::open(
                std::slice::from_ref(&unet_weights),
                lora,
                args.lora_scale,
            )?;
            info!(
                "Applying UNet LoRA (scale {}) to {} layers",
                args.lora_scale, applied
            );
            build(VarBuilder::from_backend(
                Box::new(backend),
                dtype,
                device.clone(),
            ))?
        } else {
            // Stream the UNet weights with positional reads instead of an
            // mmap: model construction touches practically every page, and a
            // long-lived full-file mapping would keep all of them resident in
            // RSS. Same tradeoff as the LoRA path — peak memory is the
            // resident model plus one tensor's worth of temporaries.
            let vb = VarBuilder::from_backend(
                Box::new(crate::safetensors_stream::StreamingBackend::open(&[
                    unet_weights,
                ])?),
                dtype,
                device.clone(),
            );
            build(vb)?
        }
    };

    crate::signals::check("VAE load")?;

    // Load VAE now (rather than per-image) so batch runs reuse it too. This keeps
    // the UNet resident during decode — the same tradeoff as the DiT in FLUX.
    let vae_device = if args.vae_cpu {
        Device::Cpu
    } else {
        device.clone()
    };
    let vae_path = crate::signals::stage("VAE files", || {
        model_file("vae/diffusion_pytorch_model.safetensors")
    })?;
    weights.push(crate::hub::source_for_path(
        "vae",
        model_repo_opt,
        "vae/diffusion_pytorch_model.safetensors",
        &vae_path,
    ));
    crate::hub::log_model_size(&vae_path, "VAE");
    let vae = sd_config.build_vae(vae_path, &vae_device, DType::F32)?;
    crate::signals::check("prepare")?;

    match args.scheduler {
        SamplerType::EulerA => info!("Scheduler: Euler Ancestral"),
        SamplerType::EulerAKarras => info!("Scheduler: Euler Ancestral + Karras"),
        SamplerType::Dpm2mKarras => info!("Scheduler: DPM++ 2M Karras"),
    }

    Ok(SdxlPrepared {
        height,
        width,
        n_steps,
        vae_tile_size: args.vae_tile_size,
        vae_tile_overlap: args.vae_tile_overlap,
        guidance_scale,
        use_guide_scale,
        scheduler_type: args.scheduler,
        device: device.clone(),
        dtype,
        vae_device,
        vae_scale: 0.18215f64,
        lora_scale: args.lora_scale,
        clip_skip: args.clip_skip,
        text_embeddings,
        unet,
        vae,
        weights,
    })
}

fn generate_sdxl(p: &SdxlPrepared, request: &GenerateRequest) -> Result<()> {
    let seed = request.seed;
    let mut scheduler: Box<dyn StepScheduler> = match p.scheduler_type {
        SamplerType::EulerA => Box::new(EulerAScheduler::new(p.n_steps, seed)?),
        SamplerType::EulerAKarras => Box::new(KarrasEulerAScheduler::new(p.n_steps, seed)?),
        SamplerType::Dpm2mKarras => Box::new(Dpm2mKarrasScheduler::new(p.n_steps)?),
    };

    // Host-generated noise keeps `--seed` reproducible on every backend.
    let initial_latents =
        (crate::noise::randn(seed, &[1, 4, p.height / 8, p.width / 8], &p.device)?
            * scheduler.init_noise_sigma())?
        .to_dtype(p.dtype)?;
    // `run_steps` takes an FnMut closure; Some/None lets each step take the
    // tensor by value without cloning it.
    let mut latents = Some(initial_latents);

    let timesteps = scheduler.timesteps().to_vec();
    let n_steps = timesteps.len();
    let pb = crate::progress::denoising_bar(n_steps);
    // run_steps polls before every step and once after the last one, so a
    // Ctrl-C received during the final forward is not lost.
    let steps_result = crate::signals::run_steps("denoising", n_steps, |step| {
        let timestep = timesteps[step];
        let current = latents.take().expect("latent tensor present");
        let step_start = std::time::Instant::now();
        let latent_input = if p.use_guide_scale {
            Tensor::cat(&[&current, &current], 0)?
        } else {
            current.clone()
        };
        let latent_input = scheduler.scale_model_input(latent_input, step)?;
        let noise_pred = p
            .unet
            .forward(&latent_input, timestep as f64, &p.text_embeddings)?;
        let noise_pred = if p.use_guide_scale {
            let chunks = noise_pred.chunk(2, 0)?;
            let (uncond, cond) = (&chunks[0], &chunks[1]);
            (uncond + ((cond - uncond)? * p.guidance_scale)?)?
        } else {
            noise_pred
        };
        latents = Some(scheduler.step(&noise_pred, step, &current)?);
        let dur = step_start.elapsed();
        let eta = dur.as_secs_f32() * (n_steps.saturating_sub(step + 1)) as f32;
        pb.set_message(format!("{:.1}s/step  ETA {:.0}s", dur.as_secs_f32(), eta));
        pb.inc(1);
        Ok(())
    });
    if let Err(e) = steps_result {
        pb.finish_and_clear();
        return Err(e);
    }
    pb.finish_with_message("done");

    let latents = latents
        .expect("latent tensor present after the loop")
        .to_device(&p.vae_device)?;
    let latents_f32 = (latents.to_dtype(DType::F32)? / p.vae_scale)?;
    let img = if p.vae_tile_size > 0 {
        let tile_size = p.vae_tile_size;
        let overlap = p.vae_tile_overlap;
        tracing::info!("Tiled VAE decode: tile={tile_size} overlap={overlap} (latent px)");
        crate::vae_tiling::tiled_decode(
            &latents_f32,
            tile_size,
            overlap,
            p.height,
            p.width,
            |tile| Ok(p.vae.decode(tile)?),
        )?
    } else {
        p.vae.decode(&latents_f32)?
    };
    // Tiled and non-tiled decodes both end here; a Ctrl-C during the last
    // tile/forward would otherwise be lost before the image is written.
    crate::signals::check("VAE decode")?;
    let img = img.to_device(&Device::Cpu)?;
    let img = ((img / 2.)? + 0.5)?.clamp(0f32, 1f32)?;
    let img = (img * 255.)?.to_dtype(DType::U8)?;
    crate::signals::check("save image")?;
    let out = request.output.as_str();
    image::save_image(&img.i(0)?, out)?;
    info!("Saved to {out}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn remote_args() -> Args {
        Args::parse_from(["etch", "--model", "araminta"])
    }

    fn snap(rev: &str, file: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(format!("/cache/models--org--name/snapshots/{rev}/{file}"))
    }

    fn identities_for(revisions: [&str; 4]) -> Vec<String> {
        remote_encoder_identities(
            &snap(revisions[0], "tokenizer.json"),
            &snap(revisions[1], "tokenizer.json"),
            &snap(revisions[2], "model.safetensors"),
            &snap(revisions[3], "model.safetensors"),
        )
    }

    #[test]
    fn remote_encoder_identity_positions_all_change_the_embedding_cache_key() {
        let args = remote_args();
        let base = ["aaa"; 4];
        let base_identities = identities_for(base);
        let base_key = embedding_cache_key(&args, DType::F32, true, &base_identities).expect("key");
        for i in 0..4 {
            let mut revisions = base;
            revisions[i] = "bbb";
            let identities = identities_for(revisions);
            assert_ne!(identities, base_identities, "artifact {i} identity changed");
            let key = embedding_cache_key(&args, DType::F32, true, &identities).expect("key");
            assert_ne!(
                base_key.hex(),
                key.hex(),
                "artifact {i} must change the key"
            );
        }
    }

    #[test]
    fn sdxl_key_parts_do_not_include_flux_encoding_versions() {
        let args = remote_args();
        let ids = vec!["rev:a".to_string(); 4];
        let parts = embedding_cache_key_parts(&args, DType::F32, true, &ids).expect("parts");
        assert!(
            parts
                .iter()
                .all(|p| !p.starts_with("clip_encoding=") && !p.starts_with("t5_encoding=")),
            "FLUX-only encoding versions leaked into the SDXL key: {parts:?}"
        );
        let a = embedding_cache_key(&args, DType::F32, true, &ids).expect("key a");
        let b = embedding_cache_key(&args, DType::F32, true, &ids).expect("key b");
        assert_eq!(a.hex(), b.hex(), "key must be deterministic");
    }
}
