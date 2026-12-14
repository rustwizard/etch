# Proposal

## Why

When a weight, tokenizer or VAE download fails, `hub::fetch` currently returns the raw
`hf_hub::ApiError`, so the message omits which repository and file were being fetched. A
401/403 from a gated or private repository is the most common first-run failure, and the
current error does not mention the existing `HF_TOKEN` / `huggingface-cli login` remedy.
Users see a bare "request error: status code 401" and have to guess the cause.

## What Changes

- `hub::fetch` takes the repository id in addition to the `ApiRepo` and wraps every failure
  with `failed to fetch '<file>' from '<repo>'` context while preserving the original error
  as the source/cause chain.
- Failures caused by an HTTP 401 or 403 gain a hint naming the remediation:
  set `HF_TOKEN` or run `huggingface-cli login` (gated or private repository).
- Failures caused by a transport error gain a hint to check connectivity, proxy settings or
  `HF_ENDPOINT`.
- The classification understands errors nested in `ApiError::TooManyRetries`.
- All FLUX and SDXL download call sites pass the repository id they already know.
- **Dependency:** `ureq` (version 2, already compiled transitively through `hf-hub`'s sync
  API) becomes a direct dependency so the HTTP status can be matched on its enum instead
  of parsing display strings. No new transitively compiled code is added, and no other
  crate in the candle stack is replaced.

Out of scope: retry/backoff policy, offline mode, managing or validating tokens, changing
which repositories are used, and the wording of successful-download logs.

## Capabilities

### New Capabilities

- `hub-fetch`: how downloads from the HuggingFace Hub report failures — repository and file
  context, auth hints for 401/403, network hints for transport errors, and preservation of
  the underlying cause.

### Modified Capabilities

(none)

## Impact

- `src/hub.rs`: `fetch` signature and error construction; new classification helper and
  unit tests.
- `src/flux/run.rs` (9 call sites) and `src/sdxl/run.rs` (3 call sites plus the
  local-model/Hub closure): pass the repository id.
- `Cargo.toml` / `Cargo.lock`: direct `ureq = "2"` dependency (see What Changes).
- `AGENTS.md`: note that Hub failures are contextualised in `hub::fetch`.
- `IMPROVEMENTS.md`: mark the "context for HuggingFace Hub errors" item done.
- Peak memory: no change on GPU or CPU-only runs — the change only formats error strings
  and adds no tensors, buffers or threads.
