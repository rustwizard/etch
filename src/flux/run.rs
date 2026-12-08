use crate::cache::{CacheKey, EmbeddingCache};
use crate::cli::{Args, Model, Quantization};
use crate::image;
use anyhow::{Error as E, Result};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{clip, flux, t5};
use std::collections::HashMap;
use tokenizers::Tokenizer;
use tracing::info;

use super::gguf::load_gguf;
use super::model::FluxModel;

/// Everything loaded once by `prepare` and reused by every `generate` call.
struct FluxPrepared {
    height: usize,
    width: usize,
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
}

#[derive(Default)]
pub struct FluxPipeline {
    prepared: Option<FluxPrepared>,
}

impl crate::pipeline::Pipeline for FluxPipeline {
    fn prepare(&mut self, args: &Args, device: &Device, dtype: DType) -> Result<()> {
        self.prepared = Some(prepare_flux(args, device, dtype)?);
        Ok(())
    }

    fn generate(&self, args: &Args) -> Result<()> {
        let p = self
            .prepared
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("FLUX pipeline not prepared"))?;
        generate_flux(p, args)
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
    let api = hf_hub::api::sync::Api::new()?;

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

    let cache = (!args.no_cache).then(|| EmbeddingCache::new(EmbeddingCache::default_dir()));
    if cache.is_none() {
        info!("Embedding cache disabled by --no-cache");
    }
    // dtype affects the cached embedding layout (bf16 vs f32); include it so a
    // run with a different --dtype does not reuse mismatched tensors.
    let dtype_key = format!("{dtype:?}");
    let cache_key = CacheKey::from_parts(&[
        "flux",
        &format!("{:?}", args.model),
        &args.prompt,
        &dtype_key,
    ]);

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
        let (t5_emb, clip_emb) = load_and_encode_text(args, device, dtype, &flux_device)?;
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
    let model = if let Some(gguf_path) = &args.gguf {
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
        let path = crate::hub::fetch(gguf_repo, &gguf_hf_repo, gguf_file)?;
        crate::hub::log_model_size(&path, "FLUX DiT (GGUF)");
        let vb = load_gguf(&path, gguf_file)?;
        FluxModel::Quantized(Box::new(flux::quantized_model::Flux::new(&cfg, vb)?))
    } else {
        let model_file = match args.model {
            Model::Dev => crate::hub::fetch(bf_repo_name, &bf_repo, "flux1-dev.safetensors")?,
            _ => crate::hub::fetch(bf_repo_name, &bf_repo, "flux1-schnell.safetensors")?,
        };
        crate::hub::log_model_size(&model_file, "FLUX DiT");
        // SAFETY: file is owned by the HF cache and not modified during inference.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[model_file], dtype, device)? };
        FluxModel::Full(Box::new(flux::model::Flux::new(&cfg, vb)?))
    };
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
    let ae_path = crate::hub::fetch(bf_repo_name, &bf_repo, "ae.safetensors")?;
    crate::hub::log_model_size(&ae_path, "VAE");
    // SAFETY: file is owned by the HF cache and not modified during inference.
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[ae_path], DType::F32, &vae_device)? };
    let vae_cfg = match args.model {
        Model::Dev | Model::DevGguf => flux::autoencoder::Config::dev(),
        _ => flux::autoencoder::Config::schnell(),
    };
    let vae = flux::autoencoder::AutoEncoder::new(&vae_cfg, vb)?;

    Ok(FluxPrepared {
        height,
        width,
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
    })
}

fn generate_flux(p: &FluxPrepared, args: &Args) -> Result<()> {
    // Noise is generated on the host from the seed so `--seed` is reproducible
    // on every backend, including GGUF runs that denoise on the CPU.
    let seed = args
        .seed
        .ok_or_else(|| anyhow::anyhow!("seed set before generate"))?;
    let (latent_h, latent_w) = (p.height.div_ceil(16) * 2, p.width.div_ceil(16) * 2);
    let noise = crate::noise::randn(seed, &[1, 16, latent_h, latent_w], &p.flux_device)?
        .to_dtype(p.dtype)?;
    // Patchify the noise exactly like State::new does; the other state
    // tensors (img_ids/txt_ids/txt/vec) are seed-independent and come from
    // prepare, so no per-seed copies of the embeddings are made.
    let (bs, c, h, w) = noise.dims4()?;
    let mut img = noise
        .reshape((bs, c, h / 2, 2, w / 2, 2))?
        .permute((0, 2, 4, 1, 3, 5))?
        .reshape((bs, h / 2 * w / 2, c * 4))?;
    let denoised = {
        let n_steps = p.timesteps.len().saturating_sub(1);
        let pb = crate::progress::denoising_bar(n_steps);
        for (step, window) in p.timesteps.windows(2).enumerate() {
            if crate::signals::interrupted() {
                pb.finish_and_clear();
                anyhow::bail!("interrupted by user");
            }
            let (t_curr, t_prev) = (window[0], window[1]);
            let t_vec = Tensor::full(t_curr as f32, bs, &p.flux_device)?;
            let step_start = std::time::Instant::now();
            let pred = flux::WithForward::forward(
                &p.model,
                &img,
                &p.img_ids,
                &p.t5_emb,
                &p.txt_ids,
                &t_vec,
                &p.clip_emb,
                p.guidance.as_ref(),
            )?;
            img = (img + (pred * (t_prev - t_curr))?)?;
            let dur = step_start.elapsed();
            let eta = dur.as_secs_f32() * (n_steps.saturating_sub(step + 1)) as f32;
            pb.set_message(format!("{:.1}s/step  ETA {:.0}s", dur.as_secs_f32(), eta));
            pb.inc(1);
        }
        pb.finish_with_message("done");
        img
    };
    let unpacked = flux::sampling::unpack(&denoised, p.height, p.width)?;
    // The VAE decoder weights are always F32; cast the latent to match. Without
    // this, BF16 latents from Metal inference fail with a conv2d dtype mismatch.
    let img = unpacked.to_device(&p.vae_device)?.to_dtype(DType::F32)?;

    let img = if args.vae_tile_size > 0 {
        let tile_size = args.vae_tile_size;
        let overlap = args.vae_tile_overlap;
        tracing::info!("Tiled VAE decode: tile={tile_size} overlap={overlap} (latent px)");
        crate::vae_tiling::tiled_decode(&img, tile_size, overlap, p.height, p.width, |tile| {
            Ok(p.vae.decode(tile)?)
        })?
    } else {
        p.vae.decode(&img)?
    };

    let img = img.to_device(&Device::Cpu)?;
    let img = ((img.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?.to_dtype(DType::U8)?;
    let out = args.output.as_deref().expect("output set in main");
    image::save_image(&img.i(0)?, out)?;
    info!("Saved to {out}");
    Ok(())
}

fn load_and_encode_text(
    args: &Args,
    device: &Device,
    dtype: DType,
    flux_device: &Device,
) -> Result<(Tensor, Tensor)> {
    if args.sequential_te {
        let t5_emb = load_and_encode_t5(args, device, dtype, flux_device)?;
        let clip_emb = load_and_encode_clip(args, device, dtype, flux_device)?;
        Ok((t5_emb, clip_emb))
    } else {
        // T5 and CLIP are independent — load and encode in parallel.
        std::thread::scope(|s| {
            let t5_handle = s.spawn(|| load_and_encode_t5(args, device, dtype, flux_device));
            let clip_handle = s.spawn(|| load_and_encode_clip(args, device, dtype, flux_device));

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
    device: &Device,
    dtype: DType,
    flux_device: &Device,
) -> Result<Tensor> {
    let api = hf_hub::api::sync::Api::new()?;
    let t5_repo_id = "mcmonkey/google_t5-v1_1-xxl_encoderonly";
    let repo = api.model(t5_repo_id.to_string());
    let t5_path = crate::hub::fetch(t5_repo_id, &repo, "model.safetensors")?;
    crate::hub::log_model_size(&t5_path, "T5-v1.1-XXL");
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[t5_path], dtype, device)? };
    let config: t5::Config = serde_json::from_str(&std::fs::read_to_string(crate::hub::fetch(
        t5_repo_id,
        &repo,
        "config.json",
    )?)?)?;
    let mut model = t5::T5EncoderModel::load(vb, &config)?;
    let mt5_repo_id = "lmz/mt5-tokenizers";
    let mt5_repo = api.model(mt5_repo_id.to_string());
    let tokenizer_file = crate::hub::fetch(mt5_repo_id, &mt5_repo, "t5-v1_1-xxl.tokenizer.json")?;
    let tokenizer = Tokenizer::from_file(tokenizer_file).map_err(E::msg)?;
    let mut tokens = tokenizer
        .encode(args.prompt.as_str(), true)
        .map_err(E::msg)?
        .get_ids()
        .to_vec();
    tokens.resize(256, 0);
    let emb = model.forward(&Tensor::new(&tokens[..], device)?.unsqueeze(0)?)?;
    Ok(emb.to_device(flux_device)?)
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

fn load_and_encode_clip(
    args: &Args,
    device: &Device,
    dtype: DType,
    flux_device: &Device,
) -> Result<Tensor> {
    let api = hf_hub::api::sync::Api::new()?;
    let clip_repo_id = "openai/clip-vit-large-patch14";
    let repo = api.repo(hf_hub::Repo::model(clip_repo_id.to_string()));
    let clip_path = crate::hub::fetch(clip_repo_id, &repo, "model.safetensors")?;
    crate::hub::log_model_size(&clip_path, "CLIP ViT-L/14");
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[clip_path], dtype, device)? };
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
    let model = clip::text_model::ClipTextTransformer::new(vb.pp("text_model"), &config)?;
    let tokenizer = Tokenizer::from_file(crate::hub::fetch(clip_repo_id, &repo, "tokenizer.json")?)
        .map_err(E::msg)?;
    let tokens = tokenizer
        .encode(args.prompt.as_str(), true)
        .map_err(E::msg)?
        .get_ids()
        .to_vec();
    let emb = model.forward(&Tensor::new(&tokens[..], device)?.unsqueeze(0)?)?;
    Ok(emb.to_device(flux_device)?)
}
