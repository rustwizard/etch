## 1. Validation

- [x] 1.1 `src/cli.rs`: in `validate_args`, for `Model::Araminta`, ensure `--guidance-scale` is finite and in (0.0, 100.0], `--lora-scale` in 0.0–1.0, `--clip-skip` in 1–12, each with a message naming the flag and the range
- [x] 1.2 `src/sdxl/run.rs`: extend the existing `prepare` checks with the same bounds (finite and ≤ 100.0 for guidance) so the pipeline cannot run out of contract
- [x] 1.3 `src/cli.rs` tests: `sdxl_flag_bounds_validation` covering accepted defaults and boundaries, and rejected `inf`, `NaN`, `100.1`, `--lora-scale 1.5`, `--clip-skip 0`, `--clip-skip 13`; also assert FLUX models are not constrained by these flags

## 2. Documentation

- [x] 2.1 `AGENTS.md`: state the accepted range in the `--guidance-scale` gotcha

## 3. Delivery

- [x] 3.1 Run `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`
- [x] 3.2 `openspec validate validate-flag-bounds --strict`, archive, commit and push to `master`
