use crate::cache::{CacheKey, EmbeddingCache};
use crate::cli::{Args, Model, Quantization};
use crate::image;
use crate::manifest::WeightSource;
use crate::pipeline::{GenerateRequest, Pipeline, PreparedDescription, PreparedPipeline};
use anyhow::{Error as E, Result};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{clip, flux, t5};
use std::collections::HashMap;
use std::path::PathBuf;
use tokenizers::Tokenizer;
use tracing::info;

use super::gguf::load_gguf;
use super::model::FluxModel;

/// Everything loaded once by `prepare` and reused by every `generate` call.
struct FluxPrepared {
    height: usize,
    width: usize,
    n_steps: usize,
    vae_tile_size: usize,
    vae_tile_overlap: usize,
    flux_device: Device,
    vae_device: Device,
    dtype: DType,
    timesteps: Vec<f64>,
    guidance: Option<Tensor>,
    model: FluxModel,
    vae: flux::autoencoder::AutoEncoder,
    t5_emb: Tensor,
    clip_emb: Tensor,
    // Seed-independent sampling state, built once in prepare: img_ids depends
    // only on height/width, txt_ids only on the T5 sequence length. With
    // batch size 1, txt/vec are the embeddings themselves (no repeat copies).
    img_ids: Tensor,
    txt_ids: Tensor,
    quantization: Option<String>,
    weights: Vec<WeightSource>,
}

/// Unprepared FLUX builder; `prepare` consumes it and returns a prepared
/// pipeline, so the compiler prevents generating with unloaded weights.
pub struct FluxPipeline;

impl Pipeline for FluxPipeline {
    fn prepare(
        self: Box<Self>,
        args: &Args,
        device: &Device,
        dtype: DType,
    ) -> Result<Box<dyn PreparedPipeline>> {
        Ok(Box::new(prepare_flux(args, device, dtype)?))
    }
}

impl PreparedPipeline for FluxPrepared {
    fn generate(&self, request: &GenerateRequest) -> Result<()> {
        generate_flux(self, request)
    }

    fn description(&self) -> PreparedDescription {
        PreparedDescription {
            height: self.height,
            width: self.width,
            steps: self.n_steps,
            dtype: self.dtype,
            quantization: self.quantization.clone(),
            lora_scale: None,
            clip_skip: None,
            weights: self.weights.clone(),
        }
    }
}

fn prepare_flux(args: &Args, device: &Device, dtype: DType) -> Result<FluxPrepared> {
    let height = args.height.unwrap_or(768);
    let width = args.width.unwrap_or(1360);
    crate::cli::validate_dimensions(height, width, 16)?;
    // The VAE latent is pixels/8; tiling misconfiguration must fail here,
    // not after the whole denoising run.
    crate::cli::validate_vae_tiling(
        args.vae_tile_size,
        args.vae_tile_overlap,
        height / 8,
        width / 8,
    )?;
    crate::signals::check("prepare")?;
    let api = crate::hub::client()?;
    let mut weights: Vec<WeightSource> = Vec::new();
    let quantization = effective_quantization(args);

    // GGUF weights live in CPU RAM; run the entire DiT on CPU to avoid device
    // mismatches (layer norms, biases all come from the CPU VarBuilder) and to
    // prevent Metal OOM from T5 (9.5 GB) and GGUF (7–12 GB) overlapping.
    // T5 and CLIP still encode on Metal for speed; only their small output
    // embeddings are moved to CPU before FLUX inference.
    let is_gguf = args.gguf.is_some() || matches!(args.model, Model::SchnellGguf | Model::DevGguf);
    let flux_device = if is_gguf { Device::Cpu } else { device.clone() };
    // GGUF weights dequantize to F32; mixing BF16 tensors with F32 weights fails in matmul.
    let dtype = if is_gguf { DType::F32 } else { dtype };

    let bf_repo_name = match args.model {
        Model::Dev | Model::DevGguf => "black-forest-labs/FLUX.1-dev",
        _ => "black-forest-labs/FLUX.1-schnell",
    };
    let bf_repo = api.repo(hf_hub::Repo::model(bf_repo_name.to_string()));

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

    // Resolve the text-encoder/tokenizer files up front: their effective
    // identity is part of the embedding cache key, and the paths are reused by
    // the encoder loaders below (no second resolution).
    let text_paths = resolve_text_paths(&api, &mut weights)?;
    crate::signals::check("text encoder files")?;
    let cache_key = flux_embedding_cache_key(args, dtype, &text_paths.identities());

    // A missing entry is a silent miss; an unreadable or incomplete entry
    // gets a warning with the reason and is recomputed (and overwritten).
    let cached = match cache.as_ref() {
        None => None,
        Some(cache) => match cache.get(&cache_key, &["t5_emb", "clip_emb"], &flux_device) {
            Ok(cached) => cached,
            Err(e) => {
                tracing::warn!("Ignoring unreadable embedding cache, recomputing: {e:#}");
                None
            }
        },
    };
    let (t5_emb, clip_emb) = if let Some(mut cached) = cached {
        info!("Using cached embeddings for prompt");
        (
            cached.remove("t5_emb").expect("t5_emb in cache"),
            cached.remove("clip_emb").expect("clip_emb in cache"),
        )
    } else {
        let (t5_emb, clip_emb) =
            load_and_encode_text(args, &text_paths, device, dtype, &flux_device)?;
        let mut save_map = HashMap::new();
        save_map.insert("t5_emb".to_string(), t5_emb.to_device(&Device::Cpu)?);
        save_map.insert("clip_emb".to_string(), clip_emb.to_device(&Device::Cpu)?);
        if let Some(cache) = cache.as_ref()
            && let Err(e) = cache.set(&cache_key, &save_map)
        {
            tracing::warn!("Failed to save embedding cache: {e}");
        }
        (t5_emb, clip_emb)
    };
    crate::signals::check("text encoding")?;
    info!("T5: {:?}", t5_emb.shape());
    info!("CLIP: {:?}", clip_emb.shape());

    // img_ids/txt_ids do not depend on the seed — build them once via a dummy
    // noise-shaped tensor instead of recomputing per generate() call.
    let dummy_img = Tensor::zeros(
        (1, 16, height.div_ceil(16) * 2, width.div_ceil(16) * 2),
        dtype,
        &flux_device,
    )?;
    let state = flux::sampling::State::new(&t5_emb, &clip_emb, &dummy_img)?;
    let (img_ids, txt_ids) = (state.img_ids, state.txt_ids);
    drop(dummy_img);

    // FLUX DiT
    let cfg = match args.model {
        Model::Dev | Model::DevGguf => flux::model::Config::dev(),
        _ => flux::model::Config::schnell(),
    };
    let n_steps = args.n_steps.unwrap_or(match args.model {
        Model::Dev | Model::DevGguf => 50,
        _ => 4,
    });
    let timesteps = match args.model {
        Model::Dev | Model::DevGguf => {
            flux::sampling::get_schedule(n_steps, Some((height, 0.5, 1.15)))
        }
        _ => flux::sampling::get_schedule(n_steps, None),
    };
    crate::signals::check("FLUX DiT load")?;
    let model = if let Some(gguf_path) = &args.gguf {
        weights.push(crate::hub::source_for_path(
            "dit",
            None,
            gguf_path,
            std::path::Path::new(gguf_path),
        ));
        crate::hub::log_model_size(std::path::Path::new(gguf_path), "FLUX DiT (GGUF)");
        let vb = load_gguf(gguf_path, gguf_path)?;
        FluxModel::Quantized(Box::new(flux::quantized_model::Flux::new(&cfg, vb)?))
    } else if matches!(args.model, Model::SchnellGguf | Model::DevGguf) {
        let q = match args.quantization {
            Quantization::Q8 => "Q8_0",
            Quantization::Q4 => "Q4_K_S",
        };
        let (gguf_repo, gguf_file) = match args.model {
            Model::DevGguf => ("city96/FLUX.1-dev-gguf", format!("flux1-dev-{q}.gguf")),
            _ => (
                "city96/FLUX.1-schnell-gguf",
                format!("flux1-schnell-{q}.gguf"),
            ),
        };
        let gguf_file = gguf_file.as_str();
        let gguf_hf_repo = api.repo(hf_hub::Repo::model(gguf_repo.to_string()));
        let (path, source) = crate::hub::fetch_source("dit", gguf_repo, &gguf_hf_repo, gguf_file)?;
        weights.push(source);
        crate::hub::log_model_size(&path, "FLUX DiT (GGUF)");
        let vb = load_gguf(&path, gguf_file)?;
        FluxModel::Quantized(Box::new(flux::quantized_model::Flux::new(&cfg, vb)?))
    } else {
        let model_file = match args.model {
            Model::Dev => "flux1-dev.safetensors",
            _ => "flux1-schnell.safetensors",
        };
        let (model_path, source) =
            crate::hub::fetch_source("dit", bf_repo_name, &bf_repo, model_file)?;
        weights.push(source);
        crate::hub::log_model_size(&model_path, "FLUX DiT");
        // SAFETY: file is owned by the HF cache and not modified during inference.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[model_path], dtype, device)? };
        FluxModel::Full(Box::new(flux::model::Flux::new(&cfg, vb)?))
    };
    crate::signals::check("FLUX DiT loaded")?;
    // schnell is a distilled model — guidance embedding is absent from its weights.
    // dev has guidance conditioning; a separate CLI flag keeps it from clashing
    // with --guidance-scale (SDXL) which uses a very different scale (7.5 vs 3.5).
    let guidance = match args.model {
        Model::Schnell | Model::SchnellGguf => None,
        _ => Some(Tensor::full(args.flux_guidance as f32, 1, &flux_device)?),
    };

    // VAE decode — always F32 for stable decode regardless of model dtype.
    // Optionally on CPU to keep Metal pool from growing with intermediate activations.
    let vae_device = if args.vae_cpu {
        Device::Cpu
    } else {
        device.clone()
    };
    let (ae_path, ae_source) =
        crate::hub::fetch_source("vae", bf_repo_name, &bf_repo, "ae.safetensors")?;
    weights.push(ae_source);
    crate::hub::log_model_size(&ae_path, "VAE");
    // SAFETY: file is owned by the HF cache and not modified during inference.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[ae_path], DType::F32, &vae_device)? };
    let vae_cfg = match args.model {
        Model::Dev | Model::DevGguf => flux::autoencoder::Config::dev(),
        _ => flux::autoencoder::Config::schnell(),
    };
    let vae = flux::autoencoder::AutoEncoder::new(&vae_cfg, vb)?;
    crate::signals::check("prepare")?;

    Ok(FluxPrepared {
        height,
        width,
        n_steps,
        vae_tile_size: args.vae_tile_size,
        vae_tile_overlap: args.vae_tile_overlap,
        flux_device,
        vae_device,
        dtype,
        timesteps,
        guidance,
        model,
        vae,
        t5_emb,
        clip_emb,
        img_ids,
        txt_ids,
        quantization,
        weights,
    })
}

fn generate_flux(p: &FluxPrepared, request: &GenerateRequest) -> Result<()> {
    // Noise is generated on the host from the seed so `--seed` is reproducible
    // on every backend, including GGUF runs that denoise on the CPU.
    let seed = request.seed;
    let (latent_h, latent_w) = (p.height.div_ceil(16) * 2, p.width.div_ceil(16) * 2);
    let noise = crate::noise::randn(seed, &[1, 16, latent_h, latent_w], &p.flux_device)?
        .to_dtype(p.dtype)?;
    // Patchify the noise exactly like State::new does; the other state
    // tensors (img_ids/txt_ids/txt/vec) are seed-independent and come from
    // prepare, so no per-seed copies of the embeddings are made.
    let (bs, c, h, w) = noise.dims4()?;
    let initial_img = noise
        .reshape((bs, c, h / 2, 2, w / 2, 2))?
        .permute((0, 2, 4, 1, 3, 5))?
        .reshape((bs, h / 2 * w / 2, c * 4))?;
    // `run_steps` takes an FnMut closure; Some/None lets each step take the
    // tensor by value without cloning it.
    let mut img = Some(initial_img);
    let n_steps = p.timesteps.len().saturating_sub(1);
    let pb = crate::progress::denoising_bar(n_steps);
    // run_steps polls before every step and once after the last one, so a
    // Ctrl-C received during the final forward is not lost.
    let steps_result = crate::signals::run_steps("denoising", n_steps, |step| {
        let current = img.take().expect("denoise tensor present");
        let (t_curr, t_prev) = (p.timesteps[step], p.timesteps[step + 1]);
        let t_vec = Tensor::full(t_curr as f32, bs, &p.flux_device)?;
        let step_start = std::time::Instant::now();
        let pred = flux::WithForward::forward(
            &p.model,
            &current,
            &p.img_ids,
            &p.t5_emb,
            &p.txt_ids,
            &t_vec,
            &p.clip_emb,
            p.guidance.as_ref(),
        )?;
        img = Some((current + (pred * (t_prev - t_curr))?)?);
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
    let denoised = img.expect("denoise tensor present after the loop");
    let unpacked = flux::sampling::unpack(&denoised, p.height, p.width)?;
    // The VAE decoder weights are always F32; cast the latent to match. Without
    // this, BF16 latents from Metal inference fail with a conv2d dtype mismatch.
    let img = unpacked.to_device(&p.vae_device)?.to_dtype(DType::F32)?;

    let img = if p.vae_tile_size > 0 {
        let tile_size = p.vae_tile_size;
        let overlap = p.vae_tile_overlap;
        tracing::info!("Tiled VAE decode: tile={tile_size} overlap={overlap} (latent px)");
        crate::vae_tiling::tiled_decode(&img, tile_size, overlap, p.height, p.width, |tile| {
            Ok(p.vae.decode(tile)?)
        })?
    } else {
        p.vae.decode(&img)?
    };

    // Tiled and non-tiled decodes both end here; a Ctrl-C during the last
    // tile/forward would otherwise be lost before the image is written.
    crate::signals::check("VAE decode")?;
    let img = img.to_device(&Device::Cpu)?;
    let img = ((img.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?.to_dtype(DType::U8)?;
    crate::signals::check("save image")?;
    let out = request.output.as_str();
    image::save_image(&img.i(0)?, out)?;
    info!("Saved to {out}");
    Ok(())
}

/// Paths of the text-encoder artifacts fetched for FLUX, resolved once so the
/// cache key and the encoder loaders share the same files.
struct FluxTextPaths {
    t5_model: PathBuf,
    t5_config: PathBuf,
    t5_tokenizer: PathBuf,
    clip_model: PathBuf,
    clip_tokenizer: PathBuf,
}

impl FluxTextPaths {
    /// Identity parts in a fixed order for the embedding cache key: resolved
    /// Hub snapshot revisions of every tokenizer, config and encoder file.
    fn identities(&self) -> [String; 5] {
        [
            crate::hub::cache_identity(&self.t5_model),
            crate::hub::cache_identity(&self.t5_config),
            crate::hub::cache_identity(&self.t5_tokenizer),
            crate::hub::cache_identity(&self.clip_model),
            crate::hub::cache_identity(&self.clip_tokenizer),
        ]
    }
}

fn resolve_text_paths(
    api: &hf_hub::api::sync::Api,
    weights: &mut Vec<WeightSource>,
) -> Result<FluxTextPaths> {
    let t5_repo_id = "mcmonkey/google_t5-v1_1-xxl_encoderonly";
    let t5_repo = api.model(t5_repo_id.to_string());
    let (t5_model, s) = crate::signals::stage("T5 files", || {
        crate::hub::fetch_source("t5_weights", t5_repo_id, &t5_repo, "model.safetensors")
    })?;
    weights.push(s);
    let (t5_config, s) = crate::signals::stage("T5 files", || {
        crate::hub::fetch_source("t5_config", t5_repo_id, &t5_repo, "config.json")
    })?;
    weights.push(s);
    let mt5_repo_id = "lmz/mt5-tokenizers";
    let mt5_repo = api.model(mt5_repo_id.to_string());
    let (t5_tokenizer, s) = crate::signals::stage("T5 files", || {
        crate::hub::fetch_source(
            "t5_tokenizer",
            mt5_repo_id,
            &mt5_repo,
            "t5-v1_1-xxl.tokenizer.json",
        )
    })?;
    weights.push(s);
    let clip_repo_id = "openai/clip-vit-large-patch14";
    let clip_repo = api.model(clip_repo_id.to_string());
    let (clip_model, s) = crate::signals::stage("CLIP files", || {
        crate::hub::fetch_source(
            "clip_weights",
            clip_repo_id,
            &clip_repo,
            "model.safetensors",
        )
    })?;
    weights.push(s);
    let (clip_tokenizer, s) = crate::signals::stage("CLIP files", || {
        crate::hub::fetch_source("clip_tokenizer", clip_repo_id, &clip_repo, "tokenizer.json")
    })?;
    weights.push(s);
    Ok(FluxTextPaths {
        t5_model,
        t5_config,
        t5_tokenizer,
        clip_model,
        clip_tokenizer,
    })
}

/// FLUX embedding cache key: pipeline/model/prompt/dtype plus per-encoder
/// encoding versions and the resolved identity of every tokenizer, config and
/// encoder artifact. The CLIP version was bumped when CLIP encoding started
/// truncating/padding to exactly 77 tokens, so old entries become unreachable.
const T5_ENCODING_VERSION: &str = "t5_encoding=v1";
const CLIP_ENCODING_VERSION: &str = "clip_encoding=v2";

/// Key parts in a fixed order. `clip_version` is a parameter so tests can show
/// that only the version — at fixed identities — changes the key.
fn flux_cache_key_parts(
    args: &Args,
    dtype: DType,
    identities: &[String],
    clip_version: &str,
) -> Vec<String> {
    let dtype_key = format!("{dtype:?}");
    let model_key = format!("{:?}", args.model);
    let mut parts = vec![
        "flux".to_string(),
        model_key,
        args.prompt.clone(),
        dtype_key,
        T5_ENCODING_VERSION.to_string(),
        clip_version.to_string(),
    ];
    parts.extend(identities.iter().cloned());
    parts
}

fn flux_embedding_cache_key(args: &Args, dtype: DType, identities: &[String]) -> CacheKey {
    let parts = flux_cache_key_parts(args, dtype, identities, CLIP_ENCODING_VERSION);
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    CacheKey::from_parts(&refs)
}

/// Effective quantization for the manifest: only Hub GGUF weights are chosen
/// from `--quantization`. A local `--gguf` path ignores the flag entirely
/// (the file carries its own quantization), so nothing is claimed then.
fn effective_quantization(args: &Args) -> Option<String> {
    if args.gguf.is_none() && matches!(args.model, Model::SchnellGguf | Model::DevGguf) {
        Some(crate::manifest::value_name(&args.quantization))
    } else {
        None
    }
}

/// CLIP text length for FLUX: `max_position_embeddings = 77` in the config.
const FLUX_CLIP_TOKENS: usize = 77;

/// Fit CLIP ids into exactly `max_len` positions: on truncation keep the
/// prompt prefix and append the terminal EOS; pad the rest with EOS (FLUX sets
/// `pad_with: None`, so EOS is the fallback — never token 0).
fn clip_input_ids(mut ids: Vec<u32>, eos_id: u32, max_len: usize) -> Vec<u32> {
    if ids.len() > max_len {
        ids.truncate(max_len.saturating_sub(1));
        ids.push(eos_id);
    }
    ids.resize(max_len, eos_id);
    ids
}

fn load_and_encode_text(
    args: &Args,
    paths: &FluxTextPaths,
    device: &Device,
    dtype: DType,
    flux_device: &Device,
) -> Result<(Tensor, Tensor)> {
    crate::signals::check("text encoding")?;
    if args.sequential_te {
        let t5_emb = load_and_encode_t5(args, paths, device, dtype, flux_device)?;
        let clip_emb = load_and_encode_clip(args, paths, device, dtype, flux_device)?;
        Ok((t5_emb, clip_emb))
    } else {
        // T5 and CLIP are independent — load and encode in parallel.
        std::thread::scope(|s| {
            let t5_handle = s.spawn(|| load_and_encode_t5(args, paths, device, dtype, flux_device));
            let clip_handle =
                s.spawn(|| load_and_encode_clip(args, paths, device, dtype, flux_device));

            let t5_emb = t5_handle
                .join()
                .map_err(|e| anyhow::anyhow!("T5 thread panicked: {e:?}"))??;
            let clip_emb = clip_handle
                .join()
                .map_err(|e| anyhow::anyhow!("CLIP thread panicked: {e:?}"))??;
            Ok((t5_emb, clip_emb))
        })
    }
}

fn load_and_encode_t5(
    args: &Args,
    paths: &FluxTextPaths,
    device: &Device,
    dtype: DType,
    flux_device: &Device,
) -> Result<Tensor> {
    let mut model = crate::signals::stage("T5 load", || -> Result<t5::T5EncoderModel> {
        crate::hub::log_model_size(&paths.t5_model, "T5-v1.1-XXL");
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&paths.t5_model),
                dtype,
                device,
            )?
        };
        let config: t5::Config = serde_json::from_str(&std::fs::read_to_string(&paths.t5_config)?)?;
        Ok(t5::T5EncoderModel::load(vb, &config)?)
    })?;
    let tokens = crate::signals::stage("T5 tokenize", || -> Result<Vec<u32>> {
        let tokenizer = Tokenizer::from_file(&paths.t5_tokenizer).map_err(E::msg)?;
        let mut tokens = tokenizer
            .encode(args.prompt.as_str(), true)
            .map_err(E::msg)?
            .get_ids()
            .to_vec();
        tokens.resize(256, 0);
        Ok(tokens)
    })?;
    let emb = crate::signals::stage("T5 encode", || -> Result<Tensor> {
        Ok(model.forward(&Tensor::new(&tokens[..], device)?.unsqueeze(0)?)?)
    })?;
    crate::signals::stage("T5 encode", || Ok(emb.to_device(flux_device)?))
}

fn load_and_encode_clip(
    args: &Args,
    paths: &FluxTextPaths,
    device: &Device,
    dtype: DType,
    flux_device: &Device,
) -> Result<Tensor> {
    let model = crate::signals::stage(
        "CLIP load",
        || -> Result<clip::text_model::ClipTextTransformer> {
            crate::hub::log_model_size(&paths.clip_model, "CLIP ViT-L/14");
            let vb = unsafe {
                VarBuilder::from_mmaped_safetensors(
                    std::slice::from_ref(&paths.clip_model),
                    dtype,
                    device,
                )?
            };
            let config = clip::text_model::ClipTextConfig {
                vocab_size: 49408,
                projection_dim: 768,
                activation: clip::text_model::Activation::QuickGelu,
                intermediate_size: 3072,
                embed_dim: 768,
                max_position_embeddings: 77,
                pad_with: None,
                num_hidden_layers: 12,
                num_attention_heads: 12,
            };
            Ok(clip::text_model::ClipTextTransformer::new(
                vb.pp("text_model"),
                &config,
            )?)
        },
    )?;
    let tokens = crate::signals::stage("CLIP tokenize", || -> Result<Vec<u32>> {
        let tokenizer = Tokenizer::from_file(&paths.clip_tokenizer).map_err(E::msg)?;
        let eos_id = tokenizer
            .token_to_id("<|endoftext|>")
            .ok_or_else(|| anyhow::anyhow!("CLIP tokenizer has no <|endoftext|> token"))?;
        let ids = tokenizer
            .encode(args.prompt.as_str(), true)
            .map_err(E::msg)?
            .get_ids()
            .to_vec();
        // FLUX CLIP has max_position_embeddings=77 and pad_with=None; raw ids
        // longer than 77 used to fail at the position embedding.
        Ok(clip_input_ids(ids, eos_id, FLUX_CLIP_TOKENS))
    })?;
    let emb = crate::signals::stage("CLIP encode", || -> Result<Tensor> {
        Ok(model.forward(&Tensor::new(tokens.as_slice(), device)?.unsqueeze(0)?)?)
    })?;
    crate::signals::stage("CLIP encode", || Ok(emb.to_device(flux_device)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    /// The inline noise patchify in `generate_flux` must produce exactly what
    /// candle's `State::new` builds — guard against candle changing the layout.
    #[test]
    fn patchify_matches_state_new() -> Result<()> {
        let dev = Device::Cpu;
        let img = Tensor::randn(0f32, 1f32, (1, 16, 6, 8), &dev)?;
        let t5 = Tensor::zeros((1, 5, 4), DType::F32, &dev)?;
        let clip = Tensor::zeros((1, 8), DType::F32, &dev)?;
        let state = flux::sampling::State::new(&t5, &clip, &img)?;
        let (bs, c, h, w) = img.dims4()?;
        let patched = img
            .reshape((bs, c, h / 2, 2, w / 2, 2))?
            .permute((0, 2, 4, 1, 3, 5))?
            .reshape((bs, h / 2 * w / 2, c * 4))?;
        assert_eq!(patched.shape(), state.img.shape());
        let diff = (patched - state.img)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(diff, 0.0);
        Ok(())
    }

    #[test]
    fn clip_ids_are_always_77_with_terminal_eos_and_eos_padding() {
        let eos = 49407u32;
        // Short prompt: pad with EOS, keep the existing terminal EOS.
        let short = clip_input_ids(vec![49406, 10, 20, 49407], eos, 77);
        assert_eq!(short.len(), 77);
        assert_eq!(&short[..4], &[49406, 10, 20, 49407]);
        assert!(short[4..].iter().all(|&t| t == eos), "must pad with EOS");
        // Exactly the boundary: unchanged.
        let exact: Vec<u32> = (0..77)
            .map(|i| if i == 76 { eos } else { i as u32 })
            .collect();
        assert_eq!(clip_input_ids(exact.clone(), eos, 77), exact);
        // Over the boundary: truncated, terminal EOS preserved.
        let long: Vec<u32> = (1..101).collect();
        let out = clip_input_ids(long, eos, 77);
        assert_eq!(out.len(), 77);
        assert_eq!(&out[..76], &(1..77).collect::<Vec<u32>>()[..]);
        assert_eq!(out[76], eos, "terminal EOS must survive truncation");
        assert!(out.iter().all(|&t| t != 0), "no mechanical zero padding");
    }

    fn cache_args() -> Args {
        Args::parse_from(["etch", "--model", "schnell", "--prompt", "a cat"])
    }

    #[test]
    fn flux_cache_key_is_bound_to_encoding_version_and_remote_identity() {
        let args = cache_args();
        let ids = vec!["rev:aaa".to_string(); 5];
        let key = |version: &str| {
            let parts = flux_cache_key_parts(&args, DType::F32, &ids, version);
            let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
            CacheKey::from_parts(&refs)
        };
        // At fixed identities only the CLIP encoding version differs.
        assert_ne!(
            key("clip_encoding=v1").hex(),
            key(CLIP_ENCODING_VERSION).hex(),
            "the CLIP encoding version alone must change the key"
        );
        let legacy = CacheKey::from_parts(&["flux", "Schnell", "a cat", "F32"]);
        assert_ne!(key(CLIP_ENCODING_VERSION).hex(), legacy.hex());

        let ids_b = vec!["rev:bbb".to_string(); 5];
        let b = flux_embedding_cache_key(&args, DType::F32, &ids_b);
        assert_ne!(key(CLIP_ENCODING_VERSION).hex(), b.hex());
    }

    fn text_paths_with(revisions: [&str; 5]) -> FluxTextPaths {
        let snap = |rev: &str, file: &str| {
            PathBuf::from(format!("/cache/models--org--name/snapshots/{rev}/{file}"))
        };
        FluxTextPaths {
            t5_model: snap(revisions[0], "model.safetensors"),
            t5_config: snap(revisions[1], "config.json"),
            t5_tokenizer: snap(revisions[2], "tokenizer.json"),
            clip_model: snap(revisions[3], "model.safetensors"),
            clip_tokenizer: snap(revisions[4], "tokenizer.json"),
        }
    }

    #[test]
    fn flux_cache_key_changes_when_any_remote_artifact_revision_changes() {
        let args = cache_args();
        let base = ["aaa"; 5];
        let base_identities = text_paths_with(base).identities();
        let base_key = flux_embedding_cache_key(&args, DType::F32, &base_identities);
        for i in 0..5 {
            let mut revs = base;
            revs[i] = "bbb";
            let identities = text_paths_with(revs).identities();
            assert_ne!(identities, base_identities, "artifact {i} identity changed");
            let key = flux_embedding_cache_key(&args, DType::F32, &identities);
            assert_ne!(
                base_key.hex(),
                key.hex(),
                "artifact {i} revision change must change the key"
            );
        }
    }

    #[test]
    fn local_gguf_does_not_claim_the_ignored_quantization_flag() {
        let q = |argv: &[&str]| effective_quantization(&Args::parse_from(argv));
        assert_eq!(q(&["etch", "--model", "dev-gguf"]).as_deref(), Some("q8"));
        assert_eq!(
            q(&["etch", "--model", "dev-gguf", "--quantization", "q4"]).as_deref(),
            Some("q4")
        );
        assert_eq!(
            q(&[
                "etch",
                "--model",
                "dev-gguf",
                "--gguf",
                "local-flux1-dev-Q4_K_S.gguf"
            ]),
            None,
            "local GGUF ignores --quantization, so the manifest must not claim q8"
        );
        assert_eq!(q(&["etch", "--model", "schnell"]), None);
    }
}
