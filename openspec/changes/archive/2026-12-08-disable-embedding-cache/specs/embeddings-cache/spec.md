## ADDED Requirements

### Requirement: Cache can be disabled per run
When `--no-cache` is given, the run SHALL NOT read any cache entry, SHALL NOT write one,
and SHALL NOT compute the file digests that exist only to key the cache (LoRA contents and
`--local-model` embedding files). Embeddings SHALL be computed from the prompt exactly as
on a cold cache, the run SHALL log that the cache is disabled, and the cache directory
SHALL be left untouched.

#### Scenario: First run with the cache disabled
- **WHEN** `etch --prompt "a cat" --no-cache` runs and the cache already holds an entry
  for that prompt
- **THEN** the entry is not read, the prompt is encoded again, and no new entry is written

#### Scenario: Repeated runs with the cache disabled
- **WHEN** the same command runs twice with `--no-cache`
- **THEN** both runs encode the prompt from scratch and the cache directory is unchanged

#### Scenario: Cache disabled with a local model
- **WHEN** `--local-model` or `--lora` is combined with `--no-cache`
- **THEN** the run skips hashing those weight files and still produces the image
