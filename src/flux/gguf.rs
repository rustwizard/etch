use anyhow::Result;
use candle_core::Device;
use candle_transformers::quantized_var_builder::VarBuilder as QVarBuilder;

pub(crate) fn load_gguf(path: impl AsRef<std::path::Path>, label: &str) -> Result<QVarBuilder> {
    tracing::info!("Loading GGUF: {label}...");
    let vb = QVarBuilder::from_gguf(path, &Device::Cpu)?;
    tracing::info!("GGUF loaded: {label}");
    Ok(vb)
}
