# Tasks

Documentation-only change: every task below is a review or verification step, and no task
changes code, flags, defaults or dependencies.

## 1. Verify the baseline against the code

- [ ] 1.1 Check `openspec/changes/add-baseline-specs/specs/cli/spec.md` against the parser: run `grep -n "default_value\|value_enum\|bail\|ensure" src/cli.rs` and confirm every flag, default, enum value, bound and error message named in the spec matches the code, correcting the spec where it does not
- [ ] 1.2 Check `flux-pipeline/spec.md` against `src/flux/run.rs`: verify the 768×1360 defaults, the 4/50 step defaults, the `--flux-guidance`-only-for-dev rule, the GGUF CPU/F32 pinning and the tiling validation against `height / 8` by reading those call sites, then correct the spec if any claim is wrong
- [ ] 1.3 Check `sdxl-pipeline/spec.md` against `src/sdxl/run.rs` and `src/schedulers.rs`: verify the 768×1024 defaults, 20 steps, the `guidance_scale > 1.0` CFG batch rule, the 1–12 clip-skip bound, the local-model file list and the LoRA key check by reading those sites, then correct the spec if any claim is wrong
- [ ] 1.4 Check `embeddings-cache/spec.md` against `src/cache.rs` and both pipelines' key construction: confirm the key parts for FLUX and SDXL, the `~/.cache/etch/embeddings/` location, the temp-file-then-rename write and the miss-versus-error distinction, then correct the spec if any claim is wrong
- [ ] 1.5 Check `runtime-safety/spec.md` against `src/main.rs`, `src/device.rs`, `src/signals.rs`, `src/logger.rs` and `src/image.rs`: confirm the device fallback, the BF16/F32 defaults, exit code 130, batch failure continuation and the `log.jsonl` field list, then correct the spec if any claim is wrong

## 2. Anchor scenarios to existing tests

- [ ] 2.1 Run `cargo test` and confirm all unit tests still pass (59 today), since several scenarios in `cli`, `embeddings-cache` and `flux-pipeline` rest on them
- [ ] 2.2 Record which scenarios are already covered by a named unit test and which stay manual (`--cpu --n-steps 1` smoke run) in the change's `design.md`, then verify every named test exists with `cargo test -- --list | grep <name>`

## 3. Keep the docs coherent

- [ ] 3.1 Add one line to the OpenSpec section of `AGENTS.md` stating that `openspec/specs/` is the normative behavior contract and `AGENTS.md` is the architecture guide, and verify with `grep -n "openspec/specs" AGENTS.md`
- [ ] 3.2 Diff the `AGENTS.md` CLI table against `cli/spec.md` and resolve every mismatch (either fix the spec or note the intended change in a follow-up proposal), verified by reading both side by side

## 4. Validate the change

- [ ] 4.1 Run `openspec validate add-baseline-specs --strict` and confirm it reports the change as valid with no warnings
- [ ] 4.2 Run `openspec status --change add-baseline-specs` and confirm `proposal`, `specs`, `design` and `tasks` all read `done`

## Workflow follow-up

- Archive the change with `openspec archive add-baseline-specs --yes` once review is complete.
- Verify the archive by running `openspec list --specs` (five capabilities) and `openspec show cli --type spec` (renders requirements and scenarios), and confirm `openspec/changes/archive/` contains the change.
- Follow-up changes to raise separately, not as part of this baseline: adding `openspec validate --all` to CI, supporting seeded noise on CPU, and versioning the `log.jsonl` record shape.
