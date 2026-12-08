# Design

## Context

See proposal.md — Why. The relevant current state:

- `src/hub.rs` has a single helper `fetch(repo: &ApiRepo, filename: &str)` used by both
  pipelines; it logs the file name and returns `repo.get(filename)?`, so the raw
  `hf_hub::ApiError` reaches the user unchanged.
- `hf_hub::api::sync::ApiRepo` keeps its repository private and exposes no repo-id
  accessor; the only public accessor is `url(filename)`.
- `hf_hub::ApiError::RequestError` carries a boxed `ureq::Error`, whose `Status(u16, ..)`
  variant holds the HTTP code. `TooManyRetries(Box<ApiError>)` can wrap any inner error.
- `ureq` 2 is already compiled into the binary through `hf-hub`'s sync API, but `etch`
  does not depend on it directly, so the enum cannot be named.

## Goals / Non-Goals

**Goals:**
- One contextualisation point (`src/hub.rs`) shared by every Hub download.
- Compile-time checked classification of auth (401/403) and transport failures.
- Unit-testable without network access or a model download.

**Non-Goals:**
- Changing retry behaviour, logging of successful downloads, or which repos are used.
- Adding user-facing flags for tokens or endpoints.

## Decisions

### Decision: Pass the repository id to `fetch` explicitly

`fetch` becomes `fetch(repo_id: &str, repo: &ApiRepo, filename: &str)`. Call sites already
hold the repo id (they construct the repo with it), so this is a mechanical change rather
than a new source of truth.

Alternatives considered:
- Derive the id from `ApiRepo::url(filename)` by parsing `{endpoint}/{repo_id}/resolve/…`.
  Rejected: the endpoint can carry path segments (`HF_ENDPOINT` mirrors), so parsing is
  guessing in an error path.
- Wrap `ApiRepo` plus the id in a new type. Rejected: churn at every construction site
  without a behavioural gain.

### Decision: Depend on `ureq` 2 directly for status matching

Matching `ureq::Error::Status(401 | 403, _)` and `ureq::Error::Transport(_)` requires the
crate in scope. `ureq` 2 is already in the dependency graph through `hf-hub`'s sync API,
so the direct edge adds no new transitively compiled code; the `"2"` requirement resolves
to the same version `hf-hub` selects.

Alternatives considered:
- Match on the `Display`/`Debug` string ("status code 401"). Rejected: it silently stops
  matching when `hf-hub` or `ureq` changes wording, with no compile error.
- Skip classification and always print a combined hint. Rejected: the item asks for the
  auth hint on 401/403 specifically, and a network hint on a 404 is noise.

### Decision: Build the client with `ApiBuilder::from_env()` and pass `HF_TOKEN`

`hf_hub::api::sync::Api::new()` hard-codes `https://huggingface.co` and reads only the
token file written by `huggingface-cli login`, so hints pointing at `HF_ENDPOINT`/`HF_TOKEN`
would describe knobs the process ignores. `hub::client()` therefore builds the client from
`ApiBuilder::from_env()` (honours `HF_ENDPOINT`, `HF_HOME`) and calls `with_token` with a
non-empty `HF_TOKEN`. `tests/hub_endpoint.rs` points the binary at a local HTTP endpoint and
asserts the request URL and `Authorization: Bearer` header, keeping the hints honest.

Alternatives considered:
- Leave `Api::new()` and drop `HF_ENDPOINT`/`HF_TOKEN` from the hints. Rejected: the item
  explicitly names `HF_TOKEN`, and the endpoint hint is the standard mirror escape hatch.

### Decision: Context via `anyhow`, hint appended to the context line

`anyhow::Error::new(err).context(format!("failed to fetch '{file}' from '{repo}'{hint}"))`
preserves the original `ApiError` as the source, so `{e:#}` prints the whole chain. Weight
loading runs in the fatal `prepare()` before the per-seed loop, so the message reaches the
terminal instead of a `log.jsonl` failure entry. The hint lives on the context line so a
single-line message already contains the remediation; the hint text is chosen by:

- 401/403 (recursively through `TooManyRetries`): gated/private repository → set
  `HF_TOKEN` or run `huggingface-cli login`.
- `ureq::Error::Transport` (recursively through `TooManyRetries`): connectivity, proxy or
  `HF_ENDPOINT`.
- Anything else (404, corrupt cache file, lock contention, I/O): context only, no hint.

### Decision: Classification helper is private and unit-tested

`fn error_hint(err: &ApiError) -> Option<&'static str>` is pure, so tests construct
`ApiError::RequestError(Box::new(ureq::Error::Status(401, ureq::Response::new(401, "Unauthorized", "")?)))`
and the `TooManyRetries` wrapper without touching the network. A test also asserts the
context string contains repo and file and that `source()` still yields the inner error.

## Risks / Trade-offs

- [Direct `ureq` dep may drift from `hf-hub`'s] → a future `hf-hub` bump to a different
  HTTP client or `ureq` 3 turns the pattern match into a compile error, which is the safe
  failure: it forces this module to be revisited instead of silently dropping hints.
- [Longer failure records in `log.jsonl`] → intended; the record now carries the source
  error plus context. No schema change.
- [Hint wording assumes the public Hub endpoints] → the hint names only documented
  remedies (`HF_TOKEN`, `huggingface-cli login`, `HF_ENDPOINT`); custom auth setups still
  see the original Hub error.
- [Error text is user-facing] → no flag, exit code or output path changes, so the CLI
  contract is unaffected.

## Migration Plan

No migration: no data or CLI contract changes. Rollback is reverting the commit; the
helper signature is internal to the crate.

## Open Questions

None.
