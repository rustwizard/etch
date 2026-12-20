use crate::cli::{Args, Model};
use crate::manifest::WeightSource;
use anyhow::Result;
use candle_core::{DType, Device};

/// Everything that can differ between images of one prepared run.
///
/// Resolved settings (dimensions, steps, guidance, tiling, dtype, model
/// weights, text embeddings) live in the prepared pipeline, not in this
/// request, so generate cannot see a configuration that disagrees with the
/// loaded weights.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub seed: u64,
    pub output: String,
}

/// Effective, resolved values a prepared pipeline contributes to the run
/// manifest. Defaults (steps, dimensions, dtype overrides for GGUF) are
/// resolved in exactly one place: the pipeline that uses them.
#[derive(Debug, Clone)]
pub struct PreparedDescription {
    pub height: usize,
    pub width: usize,
    pub steps: usize,
    pub dtype: DType,
    /// Effective quantization: set only when the actual loaded weights were
    /// selected from `--quantization` (Hub GGUF). A local `--gguf` path ignores
    /// the flag, so its effective quantization stays `None`.
    pub quantization: Option<String>,
    /// Effective SDXL LoRA scale (None for FLUX, where the flag is ignored).
    pub lora_scale: Option<f64>,
    /// Effective SDXL CLIP skip (None for FLUX).
    pub clip_skip: Option<usize>,
    pub weights: Vec<WeightSource>,
}

/// An unprepared pipeline builder: `prepare` consumes it and returns a
/// prepared pipeline, so `generate` cannot be called before preparation.
pub trait Pipeline {
    fn prepare(
        self: Box<Self>,
        args: &Args,
        device: &Device,
        dtype: DType,
    ) -> Result<Box<dyn PreparedPipeline>>;
}

/// A pipeline whose weights and resolved configuration are already loaded.
pub trait PreparedPipeline {
    fn generate(&self, request: &GenerateRequest) -> Result<()>;
    fn description(&self) -> PreparedDescription;
}

pub fn for_model(model: Model) -> Box<dyn Pipeline> {
    match model {
        Model::Schnell | Model::Dev | Model::SchnellGguf | Model::DevGguf => {
            Box::new(crate::flux::FluxPipeline)
        }
        Model::Araminta => Box::new(crate::sdxl::SdxlPipeline),
    }
}
