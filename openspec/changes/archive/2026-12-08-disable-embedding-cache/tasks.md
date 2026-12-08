## 1. Flag

- [x] 1.1 `src/cli.rs`: add `--no-cache` bool to `Args` with a doc comment
- [x] 1.2 `src/cli.rs`: add `--no-cache default=[] values=[]` to the pinned CLI surface so the contract test covers it

## 2. Pipelines

- [x] 2.1 `src/flux/run.rs`: construct the cache only when `--no-cache` is absent; skip `get` and `set` otherwise; log the disabled state
- [x] 2.2 `src/sdxl/run.rs`: same, and build no cache key (no LoRA/local-model digests) when the cache is disabled
- [x] 2.3 `src/cli.rs` tests: assert `--no-cache` parses as a boolean and defaults to false

## 3. Documentation

- [x] 3.1 `AGENTS.md`: CLI table row and embedding-cache gotcha note

## 4. Delivery

- [x] 4.1 Run `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`
- [x] 4.2 `openspec validate disable-embedding-cache --strict`, archive, commit and push to `master`
