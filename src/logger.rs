use crate::manifest::RunManifest;
use anyhow::Result;

pub fn write_log_entry(
    out_path: &str,
    manifest: &RunManifest,
    seed: u64,
    elapsed_secs: f32,
) -> Result<()> {
    write_entry(out_path, manifest, seed, elapsed_secs, None)
}

pub fn write_log_failure(
    out_path: &str,
    manifest: &RunManifest,
    seed: u64,
    err: &anyhow::Error,
) -> Result<()> {
    write_entry(out_path, manifest, seed, 0.0, Some(err))
}

fn write_entry(
    out_path: &str,
    manifest: &RunManifest,
    seed: u64,
    elapsed_secs: f32,
    err: Option<&anyhow::Error>,
) -> Result<()> {
    let log_path = std::path::Path::new(out_path)
        .parent()
        .unwrap_or(std::path::Path::new("."))
        .join("log.jsonl");
    // Additive schema v2: the historical top-level fields stay readable, with
    // canonical names and effective (not requested/null) step counts; the
    // full resolved configuration and weight provenance live in `manifest`.
    let mut entry = serde_json::json!({
        "schema_version": manifest.schema_version,
        "file": out_path,
        "seed": seed,
        "prompt": manifest.prompt,
        "model": manifest.model,
        "steps": manifest.steps,
        "status": if err.is_some() { "failed" } else { "ok" },
        "manifest": manifest,
    });
    if err.is_none() {
        entry["elapsed_secs"] = serde_json::json!(elapsed_secs);
    }
    if let Some(e) = err {
        entry["error"] = serde_json::json!(format!("{e:#}"));
    }
    if let Some(scheduler) = &manifest.scheduler {
        entry["scheduler"] = serde_json::json!(scheduler);
    }
    if let Some(guidance) = manifest.guidance_scale {
        entry["guidance_scale"] = serde_json::json!(guidance);
    }
    if let Some(uncond) = &manifest.uncond_prompt {
        entry["uncond_prompt"] = serde_json::json!(uncond);
    }
    // Build the full line first, then issue a single write_all. The file is
    // opened with append(true): O_APPEND on POSIX (atomic seek-to-end + write)
    // and FILE_APPEND_DATA on Windows — both guarantee concurrent appends do
    // not interleave. writeln! would not: its formatting adaptor can split the
    // line across multiple write syscalls, letting parallel runs corrupt the
    // log mid-line.
    let line = format!("{entry}\n");
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;
    use std::io::Write as _;
    log.write_all(line.as_bytes())?;
    Ok(())
}
