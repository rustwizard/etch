# Spec Delta — flux-pipeline

## MODIFIED Requirements

### Requirement: Text encoding with two encoders
FLUX SHALL encode the prompt with T5-v1.1-XXL (padded or truncated to 256 tokens) and
CLIP ViT-L/14 (exactly 77 positions) and use both embeddings as conditioning. CLIP ids
SHALL be truncated within 77 tokens while preserving a terminal EOS, and padded to 77
with EOS (`pad_with` is None), never token 0. The two encoders SHALL be loaded and run
in parallel by default, and one at a time when `--sequential-te` is given.

#### Scenario: Parallel text encoders
- **WHEN** `etch --model schnell --prompt "a cat"` runs without `--sequential-te`
- **THEN** both encoders are loaded concurrently and both embeddings are used

#### Scenario: Sequential text encoders
- **WHEN** `--sequential-te` is given
- **THEN** T5 finishes loading and encoding before CLIP starts, reducing peak memory at
  the cost of a slower start

#### Scenario: CLIP prompt longer than 77 tokens
- **WHEN** the prompt encodes to more than 77 CLIP tokens
- **THEN** the input is truncated to 77 positions with a terminal EOS and does not fail
  in the position embedding

#### Scenario: Short CLIP prompt
- **WHEN** the prompt encodes to fewer than 77 tokens
- **THEN** the input is padded to 77 positions with EOS
