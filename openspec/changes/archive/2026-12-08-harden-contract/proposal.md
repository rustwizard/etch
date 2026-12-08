# Proposal

## Why

The repository now has a normative spec set in `openspec/specs/`, but nothing enforces it.
CI never runs `openspec validate`, so a malformed delta, a renamed capability or a
requirement without scenarios lands silently and the next archive spreads the damage into
the main specs. The CLI contract is equally unprotected: `cli/spec.md` promises that flag
names, defaults and enum values are stable, yet the only thing standing between a rename
and a broken user script is a reviewer remembering to notice it.

Both gaps are cheap to close and neither changes what the binary does.

## What Changes

- Add a unit test in `src/cli.rs` that pins every accepted long flag together with its
  default value(s) and enumerated values. Renaming, removing, adding or re-defaulting a
  flag then fails `cargo test` and names the difference.
- Add a CI step that runs `openspec validate --all --strict` on Node 22 with a pinned CLI
  version, before the Rust build, so a broken spec set fails in seconds instead of after
  a full compile.
- Record both gates in `AGENTS.md` (Testing and CI sections).

No flag is renamed, no default changes, no dependency is added to `Cargo.toml`, and the
runtime behavior of either pipeline is untouched.

## Capabilities

### New Capabilities

- `spec-workflow`: how the repository keeps the OpenSpec spec set valid — what CI enforces
  and what a failure means.

### Modified Capabilities

- `cli`: gains one requirement, "CLI surface pinned by tests". No existing requirement
  changes: the accepted flags, defaults and error messages stay exactly as documented.

## Impact

- Code: a test module addition in `src/cli.rs`, one step plus a `setup-node` action in
  `.github/workflows/ci.yml`, and two `AGENTS.md` paragraphs. No `src/` behavior changes.
- CI: roughly 10–20 s added (node setup plus an npm fetch), placed before the Rust
  toolchain install so spec failures fail fast.
- Peak memory: unchanged on GPU and CPU — no tensors, no model code involved.

## Out of Scope

- Bounding `--guidance-scale` (separate fix, tracked after this change).
- Seeded noise for CPU reproducibility, tiled-decode seams, and embedding-cache lifecycle.
- Running the full model smoke test in CI.

## Open Questions

- Whether the spec-set gate should later also forbid merging a `src/**` change with no
  active OpenSpec change. Deferred until the team has lived with the cheaper gate first.
