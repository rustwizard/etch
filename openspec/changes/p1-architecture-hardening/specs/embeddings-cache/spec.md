# Spec Delta — embeddings-cache

## MODIFIED Requirements

### Requirement: FLUX key composition
A FLUX embedding entry SHALL be keyed by the pipeline name, model variant, prompt,
compute dtype, per-encoder encoding versions (T5 and CLIP), and the resolved identity
(snapshot revision) of the tokenizer, config and encoder files; it SHALL store both
the T5 and the CLIP embeddings. Image size, step count and encoder loading order SHALL
NOT be part of the key.

#### Scenario: Different dtype
- **WHEN** the same prompt and model run first with BF16 and then with F32
- **THEN** the second run computes and stores its own embeddings instead of reusing the
  BF16 entry

#### Scenario: Same prompt, different resolution
- **WHEN** the same prompt and model run at two different resolutions
- **THEN** the second run reuses the cached embeddings for that prompt

#### Scenario: CLIP encoding version changed
- **WHEN** the CLIP encoding version in the key changes
- **THEN** old FLUX entries are unreachable and the prompt is encoded again

#### Scenario: Remote text encoder revision changed
- **WHEN** the Hub snapshot revision of a FLUX tokenizer, config or encoder differs
- **THEN** the cache key changes and the embeddings are recomputed

### Requirement: SDXL key composition
An SDXL embedding entry SHALL be keyed by the pipeline name, prompt, negative prompt,
guidance batch layout, compute dtype, and — when applicable — a clip-skip marker, the
SHA-256 digest of the LoRA contents with its scale, and the SHA-256 digests of the four
local-model embedding files. For the default remote model it SHALL also include the
resolved Hub snapshot revisions of both tokenizers and both text encoders. Both the
CLIP-1 and CLIP-2 embeddings SHALL be stored.

#### Scenario: Guidance layout change
- **WHEN** the same prompts run with `--guidance-scale 7.5` (batch of two) and then with
  `--guidance-scale 1.0` (batch of one)
- **THEN** the two runs use different keys and neither reuses the other's embeddings

#### Scenario: LoRA content changes at the same path
- **WHEN** a LoRA file is replaced with different weights but the path and scale stay the same
- **THEN** the key changes because it includes the file digest, and embeddings are
  recomputed rather than reused

#### Scenario: clip-skip change
- **WHEN** the same prompt runs with `--clip-skip 1` and then with `--clip-skip 2`
- **THEN** the second run computes its own embeddings instead of reusing the first entry

#### Scenario: Local model files replaced
- **WHEN** a tokenizer or text-encoder file inside `--local-model` is replaced while the
  directory path stays the same
- **THEN** the key changes and the embeddings are recomputed

#### Scenario: Remote model revision changed
- **WHEN** a remote tokenizer or text-encoder snapshot revision differs
- **THEN** the SDXL cache key changes and the embeddings are recomputed
