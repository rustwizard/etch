use anyhow::Result;
use hf_hub::api::sync::{ApiError, ApiRepo};
use std::path::PathBuf;

/// Appended to fetch errors caused by a gated or private repository.
const AUTH_HINT: &str =
    "the repository is gated or private — set HF_TOKEN or run `huggingface-cli login`";

/// Appended to fetch errors caused by a transport (connectivity) failure.
const NETWORK_HINT: &str = "network failure — check connectivity, proxy settings or HF_ENDPOINT";

/// Builds the Hub client honouring `HF_ENDPOINT` and `HF_TOKEN`.
///
/// `hf_hub::api::sync::Api::new()` ignores both variables: it always talks to
/// `https://huggingface.co` and only reads the token file written by
/// `huggingface-cli login`. Building through `ApiBuilder::from_env` picks up
/// `HF_ENDPOINT` (and `HF_HOME`), and `HF_TOKEN` is passed explicitly because
/// this hf-hub version does not read it.
pub fn client() -> Result<hf_hub::api::sync::Api> {
    use hf_hub::api::sync::ApiBuilder;

    let builder = ApiBuilder::from_env();
    let builder = match std::env::var("HF_TOKEN") {
        Ok(token) if !token.trim().is_empty() => builder.with_token(Some(token.trim().to_string())),
        _ => builder,
    };
    Ok(builder.build()?)
}

/// Wraps `repo.get(filename)` with an info log so the user sees what's being
/// fetched. On first run this coincides with an actual download; on subsequent
/// runs files are returned instantly from the local HF cache.
///
/// Failures name the repository and file and keep the Hub error as the cause;
/// credential and transport failures also get a remediation hint.
pub fn fetch(repo_id: &str, repo: &ApiRepo, filename: &str) -> Result<PathBuf> {
    tracing::info!("Fetching {filename}...");
    repo.get(filename)
        .map_err(|e| contextualize(e, repo_id, filename))
}

/// Adds repository/file context and, for auth and transport failures, a hint.
fn contextualize(err: ApiError, repo_id: &str, filename: &str) -> anyhow::Error {
    let hint = match error_hint(&err) {
        Some(hint) => format!(" ({hint})"),
        None => String::new(),
    };
    anyhow::Error::new(err).context(format!(
        "failed to fetch '{filename}' from '{repo_id}'{hint}"
    ))
}

/// Classifies a Hub error, looking through retry wrapping. Returns the hint to
/// append, or `None` when the failure needs no extra advice (e.g. a 404).
fn error_hint(err: &ApiError) -> Option<&'static str> {
    match err {
        ApiError::TooManyRetries(inner) => error_hint(inner),
        ApiError::RequestError(request) => match request.as_ref() {
            ureq::Error::Status(401 | 403, _) => Some(AUTH_HINT),
            ureq::Error::Transport(_) => Some(NETWORK_HINT),
            ureq::Error::Status(..) => None,
        },
        _ => None,
    }
}

/// Logs the on-disk size of a model weight file as an approximate loaded size.
pub fn log_model_size(path: &std::path::Path, label: &str) {
    if let Ok(meta) = std::fs::metadata(path) {
        let bytes = meta.len();
        let size_str = if bytes >= 1_073_741_824 {
            format!("{:.1} GB", bytes as f64 / 1_073_741_824.0)
        } else {
            format!("{:.0} MB", bytes as f64 / 1_048_576.0)
        };
        tracing::info!("{label}: ~{size_str} loaded");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context_for(err: ApiError) -> anyhow::Error {
        contextualize(err, "black-forest-labs/FLUX.1-dev", "ae.safetensors")
    }

    fn status_error(code: u16) -> ApiError {
        let response = ureq::Response::new(code, "status", "").expect("valid HTTP response");
        ApiError::RequestError(Box::new(ureq::Error::Status(code, response)))
    }

    #[test]
    fn error_names_repository_and_file_and_keeps_cause() {
        let err = context_for(ApiError::IoError(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "boom",
        )));
        let text = format!("{err:#}");
        assert!(text.contains("ae.safetensors"), "{text}");
        assert!(text.contains("black-forest-labs/FLUX.1-dev"), "{text}");
        let cause = err.source().expect("source chain preserved");
        assert!(cause.to_string().contains("boom"), "{cause}");
        // Non-network, non-auth failures get context but no hint.
        assert!(!text.contains("HF_TOKEN"), "{text}");
        assert!(!text.contains("HF_ENDPOINT"), "{text}");
    }

    #[test]
    fn auth_failure_suggests_token() {
        for code in [401, 403] {
            let text = format!("{:#}", context_for(status_error(code)));
            assert!(text.contains("HF_TOKEN"), "{text}");
            assert!(text.contains("huggingface-cli login"), "{text}");
        }
    }

    #[test]
    fn auth_hint_survives_retry_wrapping() {
        let wrapped = ApiError::TooManyRetries(Box::new(status_error(403)));
        let text = format!("{:#}", context_for(wrapped));
        assert!(text.contains("HF_TOKEN"), "{text}");
    }

    #[test]
    fn transport_failure_suggests_network_checks() {
        // A closed local port yields a real ureq transport error without
        // reaching the network.
        let port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind local port");
            listener.local_addr().expect("local address").port()
        };
        let transport = ureq::get(&format!("http://127.0.0.1:{port}/"))
            .timeout(std::time::Duration::from_secs(5))
            .call()
            .expect_err("connecting to a closed port must fail");
        let text = format!(
            "{:#}",
            context_for(ApiError::RequestError(Box::new(transport)))
        );
        assert!(text.contains("HF_ENDPOINT"), "{text}");
    }
}
