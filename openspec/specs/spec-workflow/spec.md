# spec-workflow Specification

## Purpose

Specifies how the repository keeps its OpenSpec spec set trustworthy: which checks run
automatically, where they run, and what a failure tells the author. The lifecycle of a
change itself (propose, apply, archive) stays documented in `AGENTS.md`; this capability
covers only the automated gate around the published specs.

## Requirements

### Requirement: Spec set validated in CI
Every push and pull request to `master` MUST validate the whole spec set with `openspec validate --all --strict` before the Rust steps run, using a pinned OpenSpec CLI version on a runtime that satisfies the CLI's engine requirement.

#### Scenario: A malformed change fails the job before compiling
- **WHEN** a change contains a requirement without scenarios, or a delta that does not parse
- **THEN** the CI job fails, and the output names the offending change together with the validation message

#### Scenario: Strict mode rejects warnings
- **WHEN** the spec set validates but emits a warning
- **THEN** the job still fails, because the workflow runs `--strict` rather than a lenient check

#### Scenario: A valid spec set lets the build continue
- **WHEN** every spec and archived change validates without warnings
- **THEN** the step succeeds and the Rust toolchain, clippy and test steps run as before

#### Scenario: The validated CLI version is pinned
- **WHEN** the OpenSpec CLI is upgraded
- **THEN** the version in the workflow must be changed deliberately, so an upstream behavior change cannot alter the gate silently

### Requirement: Metal feature compiles in CI
CI SHALL compile the crate with the `metal` feature on a macOS runner for every push and
pull request to `master`, alongside the CPU-only Linux checks. CUDA remains outside CI.

#### Scenario: Metal check runs on a pull request
- **WHEN** a pull request to `master` changes Rust code
- **THEN** a macOS job runs `cargo check --features metal` and fails the PR if the Metal
  feature does not compile
