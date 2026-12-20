# Spec Delta — embeddings-cache

## MODIFIED Requirements

### Requirement: Cache location and file naming
Embedding entries SHALL be stored under `~/.cache/etch/embeddings/` as
`<prefix>-<hash>.safetensors`, where `<prefix>` is the pipeline name (`flux` or `sdxl`)
and `<hash>` is the lowercase hex SHA-256 of the cache key. The cache directory SHALL be
created on first write. If no home directory can be determined, caching SHALL be skipped
with a warning and the run SHALL continue without it.

#### Scenario: Cache directory creation
- **WHEN** a run computes embeddings and `~/.cache/etch/embeddings/` does not exist
- **THEN** the directory is created and one entry file is written for that prompt

#### Scenario: Home directory unavailable
- **WHEN** no home directory can be determined
- **THEN** the run logs a warning, disables the embedding cache, and still generates images
