# Spec Delta

## Purpose

Defines how downloads from the HuggingFace Hub report failures: which repository and file
an error names, which remediation hint accompanies credential and network failures, and
that the underlying cause stays visible.

## ADDED Requirements

### Requirement: Download failures name repository and file
Every failure to obtain a file from the HuggingFace Hub SHALL be reported with the
repository id and the file name being fetched, and SHALL keep the original failure as the
underlying cause rather than replacing it. The run SHALL abort before denoising.

#### Scenario: Missing file in an existing repository
- **WHEN** a run fetches a file that does not exist in the repository
- **THEN** the error names the repository id and the file name, and the original Hub error
  text is still visible in the cause chain

#### Scenario: Single fetch function for all downloads
- **WHEN** any weight, tokenizer, VAE or config file is fetched through the shared helper
- **THEN** the same repository-and-file context is used for FLUX and SDXL runs alike

### Requirement: Credential failures suggest authentication
A fetch rejected with HTTP 401 or 403 SHALL add a hint that the repository is gated or
private and that the user must set `HF_TOKEN` or run `huggingface-cli login`. The hint
SHALL appear in addition to the repository/file context, not instead of it.

#### Scenario: Gated repository without a token
- **WHEN** a fetch of a gated repository fails with HTTP 401 or 403
- **THEN** the error names the repository and file and mentions `HF_TOKEN` or
  `huggingface-cli login` as the remediation

#### Scenario: Wrapped retry error
- **WHEN** the Hub client reports the 401/403 inside a retry wrapper
- **THEN** the authentication hint is still included

### Requirement: Transport failures suggest network checks
A fetch that fails because of a transport-level error SHALL add a hint to check
connectivity, proxy settings or the configured Hub endpoint (`HF_ENDPOINT`), in addition
to the repository/file context.

#### Scenario: No connectivity
- **WHEN** a fetch fails with a connection or DNS transport error
- **THEN** the error names the repository and file and suggests checking connectivity,
  proxy settings or `HF_ENDPOINT`

#### Scenario: Non-network errors stay plain
- **WHEN** a fetch fails for a reason that is neither a credential nor a transport error
- **THEN** the error still names the repository and file but adds no network or
  authentication hint
