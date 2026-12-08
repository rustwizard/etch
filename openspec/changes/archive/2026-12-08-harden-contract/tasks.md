# Tasks

## 1. Pin the CLI surface

- [x] 1.1 Add a `cli_surface_is_pinned` test to the `#[cfg(test)]` module in `src/cli.rs`: iterate `Args::command().get_arguments()`, skip the auto-generated `help`/`version` ids, render one sorted line per long flag as `--name default=[..] values=[..]`, and compare against a recorded baseline; verify `cargo test cli::tests::cli_surface_is_pinned` passes
- [x] 1.2 Prove the pin fails on drift: temporarily rename a flag (for example `lora-scale` to `lora-weight`), run `cargo test cli` and confirm the failure names both flags, then revert and confirm the test is green again
- [x] 1.3 Prove value drift is caught: temporarily add an enum variant to `SamplerType`, run `cargo test cli` and confirm the failure names `--scheduler` and the differing value set, then revert and confirm green

## 2. Validate the spec set in CI

- [x] 2.1 Add a `setup-node@v4` step (Node 22) and a `npx --yes @fission-ai/openspec@2.3.0 validate --all --strict` step with `OPENSPEC_TELEMETRY: "0"` immediately after `actions/checkout` in `.github/workflows/ci.yml`; verify the file still parses as YAML and that the identical command passes locally
- [x] 2.2 Prove the gate fails on an invalid delta: create a scratch change, remove its scenarios so validation warns, run the same command and confirm a non-zero exit naming the change, then delete the scratch change and confirm the command passes again

## 3. Document the gates

- [x] 3.1 Update the CI section of `AGENTS.md` with the validate step and the Node/CLI pin, and the Testing section with the contract test; verify with `grep -n "openspec validate\|cli_surface_is_pinned" AGENTS.md`

## 4. Validate the change

- [x] 4.1 Run `openspec validate harden-contract --strict` and confirm the change is valid with no warnings
- [x] 4.2 Run `cargo fmt --check`, `cargo clippy -- -D warnings` and `cargo test` and confirm all pass

## Workflow follow-up

- Archive with `openspec archive harden-contract --yes` after review.
- Verify the archive: `openspec list --specs` shows `spec-workflow` with four scenarios and `cli` with nine requirements, and `openspec validate --all --strict` passes.
- Follow-up proposals, not part of this change: bounding `--guidance-scale`, seeded noise on CPU, tiled-decode seam documentation, embedding-cache lifecycle.
