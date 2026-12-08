# Design

## Context

`openspec/specs/` now holds five capabilities and `cli/spec.md` declares that flag names,
defaults and enum values are a breaking contract. Neither claim is mechanically enforced:
`.github/workflows/ci.yml` runs only `fmt`, `check`, `clippy` and `test`, and nothing in
`cargo test` looks at the clap surface.

The parser lives in `src/cli.rs` as `#[derive(Parser)] pub struct Args`, so
`clap::CommandFactory::command()` exposes the whole surface — long name, default values,
possible values — from the same type the binary uses at runtime. `clap` is 4.x with the
`derive` feature; no new dependency is needed for any of this.

CI runs on `ubuntu-latest`, which ships Node 20 by default, while the OpenSpec CLI requires
Node 22.20 or newer. The workflow therefore has to select the runtime explicitly instead of
relying on whatever `node` happens to be on the runner.

## Goals / Non-Goals

**Goals:**

- A flag rename, removal, addition or default change fails `cargo test` with a diff that
  names the flag.
- A malformed or warning-producing spec set fails CI in seconds, before the Rust build.
- Zero runtime behavior change, zero new Rust dependencies, no change to accepted flags.

**Non-Goals:**

- Requiring every `src/**` change to carry an active OpenSpec change (a policy gate that
  needs a season of use before it is worth the friction).
- Pinning help text, error message wording in general, or clap's rendered layout.
- Running the model smoke test or any GPU code in CI.

## Decisions

### Snapshot the clap surface instead of the help text

The test iterates `Args::command().get_arguments()`, keeps arguments that have a long name,
and renders one sorted line per flag:

```
--n-steps default=[] values=[]
--model default=[schnell] values=[schnell,dev,schnell-gguf,dev-gguf,araminta]
```

Rejected alternative: asserting on `--help` output. Clap's wrapping, spacing and header text
change between minor versions and even between terminal widths, so a legitimate dependency
bump would force a noisy rebaseline. Per-argument iteration is stable, and the failure
message can point at exactly one flag.

Auto-generated `--help` and `--version` are skipped by argument id, because clap owns their
names and defaults and a clap upgrade may legitimately change them.

Sorted comparison keeps the diff human-sized: a removal shows one missing line, a rename
shows one removed plus one added line, and a default change shows both values on one line.

### Keep the pin in `src/cli.rs`

The test belongs in the existing `#[cfg(test)]` module of `src/cli.rs`, next to the struct it
pins. Moving a flag then means touching the definition and its pin in the same file, and the
test runs in the normal `cargo test` job with no extra harness or feature flag. A separate
`tests/cli_contract.rs` integration test would only add a second compilation target for the
same assertion, and would lose access to the crate-private helpers.

### Pin the OpenSpec CLI version in the workflow

The CI step runs `npx --yes @fission-ai/openspec@2.3.0 validate --all --strict` with
`OPENSPEC_TELEMETRY=0`, after `actions/setup-node@v4` selects Node 22.

Exact version pinning, rather than `@latest`: the gate's meaning must not change because a
publish happened. Upgrading is a one-line diff that a reviewer can see and that revalidates
the whole spec set at that moment.

Rejected alternative: adding `package.json` with the CLI as a devDependency. The repository
is a pure Cargo crate; a lockfile and `npm ci` step cost more than the pinned `npx` line,
and the runner's npm cache makes the fetch cheap anyway.

Placement: the step goes immediately after `actions/checkout`, before the Rust toolchain and
`Swatinem/rust-cache`. A broken spec set then fails in tens of seconds instead of after a
multi-minute compile, and the Rust cache is not touched.

### Fail loudly on warnings

`--strict` is deliberate: the earlier baseline work surfaced several warnings that would
have silently passed a lenient run (over-long requirement text, missing scenarios). The
repository has no legacy spec debt now, so strictness costs nothing today and prevents the
first warning from becoming permanent.

## Risks

- **clap API drift.** The test uses `get_long`, `get_default_values` and `get_possible_values`.
  If clap changes these accessors, the test fails to compile, which is a visible, one-line
  fix rather than silent rot.
- **Runner network.** `npx` fetches the CLI on every run; a registry hiccup fails the job
  spuriously. Mitigation available later: cache `~/.npm` via `actions/cache`, or vendor the
  package. Not worth the complexity at this size.
- **Node availability.** Pinning Node 22 assumes `setup-node` can download it, which is the
  supported path on GitHub-hosted runners.

## Migration

None. The change is additive: all five current specs validate under `--strict` today, and the
new test asserts the surface the binary already accepts. The first commit that adds the test
records today's flags as the pinned baseline.

## Open Questions

- Should a later change make CI reject a `src/**` diff that has no active OpenSpec change?
  Deferred: it is a policy with real friction, and the cheaper gates here are a prerequisite
  for judging whether it is worth it.
