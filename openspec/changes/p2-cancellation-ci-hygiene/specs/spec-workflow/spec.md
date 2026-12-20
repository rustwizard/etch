# Spec Delta — spec-workflow

## ADDED Requirements

### Requirement: Metal feature compiles in CI
CI SHALL compile the crate with the `metal` feature on a macOS runner for every push and
pull request to `master`, alongside the CPU-only Linux checks. CUDA remains outside CI.

#### Scenario: Metal check runs on a pull request
- **WHEN** a pull request to `master` changes Rust code
- **THEN** a macOS job runs `cargo check --features metal` and fails the PR if the Metal
  feature does not compile
