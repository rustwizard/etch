# embeddings-cache Specification

## Purpose

Defines the on-disk cache that lets repeated runs and repeated seeds skip text-encoder
loading: where entries live, which inputs make up a key, when an entry must not be
reused, and how corrupt or concurrently written entries are handled. A wrong key means
silently wrong images, so this contract is part of the observable behavior.

## Requirements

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

### Requirement: Versioned, length-prefixed keys
A cache key SHALL hash a key-format version plus each key part prefixed by its byte
length, so that different part sequences cannot collide (for example `["ab","c"]`,
`["a","bc"]` and `["abc"]`). Bumping the key-format version SHALL make every previously
written entry unreachable rather than reused.

#### Scenario: Part boundary collision
- **WHEN** two configurations produce the part lists `["ab","c"]` and `["a","bc"]`
- **THEN** they hash to different keys and cannot read each other's entries

#### Scenario: Key format upgrade
- **WHEN** the key-format version is bumped
- **THEN** entries written by the previous version are ignored and recomputed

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

### Requirement: Cache hits skip text encoding
On a cache hit the run SHALL load the stored embeddings, log that cached embeddings are
being used, and SHALL NOT load or run the text encoders. On a miss it SHALL encode the
prompt, use the result, and store it for later runs.

#### Scenario: Repeated run
- **WHEN** the same prompt and model run twice with identical cache-relevant flags
- **THEN** the second run skips text-encoder loading and reports that cached embeddings
  were used

### Requirement: Missing versus unusable entries
A missing entry SHALL be a silent miss that triggers normal computation. An entry that
exists but cannot be read, or that lacks one of the expected tensors, SHALL be reported as
an error with the reason; the pipeline SHALL log a warning, recompute the embeddings, and
overwrite the bad entry. An access failure on the entry path SHALL be reported as an error
rather than treated as a miss.

#### Scenario: Truncated entry
- **WHEN** an existing entry file cannot be parsed as safetensors
- **THEN** the run warns, recomputes the embeddings, and replaces the entry

#### Scenario: Entry missing a tensor
- **WHEN** an entry parses but does not contain the expected embedding tensor
- **THEN** the run warns with the missing tensor name, recomputes, and overwrites the entry

#### Scenario: Unreadable path
- **WHEN** the entry path exists but its metadata cannot be read (for example a symlink loop)
- **THEN** the run reports an access error instead of silently recomputing

### Requirement: Atomic, concurrency-safe writes
Entries SHALL be written to a unique temporary file in the cache directory and then
renamed over the destination, so an interrupted write cannot leave a truncated entry that
later runs would read. Temporary names SHALL be unique per process and attempt so parallel
runs do not overwrite each other's files. A failed write SHALL leave no temp file behind
and SHALL NOT fail the run.

#### Scenario: Interrupted write
- **WHEN** the process is killed after writing the temp file but before the rename
- **THEN** the previous entry, if any, is still intact and no truncated entry is visible

#### Scenario: Parallel runs
- **WHEN** two `etch` processes compute embeddings for the same key at the same time
- **THEN** neither fails on a temp-file collision and the cache ends up with a valid entry

#### Scenario: Unwritable cache directory
- **WHEN** the cache directory cannot be written to
- **THEN** the run logs a warning about the failed save and still produces the images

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
