# Tasks

## 1. Dependency and helper

- [x] 1.1 Add `ureq = { version = "2", default-features = false }` to `Cargo.toml` and
  verify `cargo check` still resolves a single ureq 2 version (`cargo tree -i ureq`).
- [x] 1.2 Rewrite `src/hub.rs` `fetch` to take `(repo_id, repo, filename)`, wrap failures
  with `failed to fetch '<file>' from '<repo>'` anyhow context, and add a private
  `error_hint(&ApiError) -> Option<&'static str>` that classifies 401/403 and
  `ureq::Error::Transport` recursively through `ApiError::TooManyRetries`.
  Verify with unit tests in `src/hub.rs`: context names repo and file, source chain keeps
  the `ApiError`, 401 and wrapped-401 produce the auth hint, transport produces the
  network hint, and an `IoError` gets no hint.

- [x] 1.3 Build the client via `hub::client()` (`ApiBuilder::from_env` + explicit
  `HF_TOKEN`) and use it in both pipelines, so the endpoint/token hints actually work.
- [x] 1.4 Add `tests/hub_endpoint.rs`: a local HTTP endpoint must receive the
  repository/file URL and the `Authorization: Bearer` header, and the CLI must fail with
  the contextualized error.

## 2. Call sites

- [x] 2.1 Update the nine `crate::hub::fetch` calls in `src/flux/run.rs` to pass their
  repository id, and verify `cargo check`.
- [x] 2.2 Update the three `crate::hub::fetch` calls in `src/sdxl/run.rs` (including the
  local-model closure) to pass the repository id, and verify `cargo check` and that a
  local `--local-model` run path still bypasses the Hub helper.

## 3. Documentation and verification

- [x] 3.1 Note in `AGENTS.md` (model loading section/gotchas) that Hub failures are
  contextualised in `hub::fetch` with auth/network hints, and mark the item done in
  `IMPROVEMENTS.md` once the PR number exists.
- [x] 3.2 Run `cargo fmt --check`, `cargo clippy --features metal -- -D warnings`,
  `cargo test` and `openspec validate hub-fetch-error-context --strict`; verify all pass
  and report the test count.

## Workflow follow-up

- Archive the change with `openspec archive hub-fetch-error-context --yes` after merge.
