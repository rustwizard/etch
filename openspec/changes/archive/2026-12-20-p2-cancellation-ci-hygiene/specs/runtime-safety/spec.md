# Spec Delta — runtime-safety

## MODIFIED Requirements

### Requirement: Graceful interrupt
The first Ctrl-C SHALL request a graceful stop; handler installation SHOULD succeed or
log a warning. Denoising loops, preparation stages (between text-encoder, LoRA, DiT/UNet
and VAE work) and every VAE tile SHALL observe it at the next checkpoint and exit with
code 130, without a failure log entry or partial image. A second Ctrl-C SHALL exit
immediately. One synchronous download or model forward is not interrupted by the first
press.

#### Scenario: First interrupt during a batch
- **WHEN** the user presses Ctrl-C once while a four-seed batch is running
- **THEN** the run stops at the next boundary, prints the force-quit hint, exits with code
  130, and logs no failure entry for the interrupted seed

#### Scenario: Second interrupt
- **WHEN** the user presses Ctrl-C twice
- **THEN** the process exits immediately with code 130 without waiting for the current step
  or VAE decode

#### Scenario: Interrupt during preparation
- **WHEN** the user presses Ctrl-C once while a text encoder, DiT/UNet or VAE is loading
- **THEN** `prepare` returns at the next checkpoint, the run exits with code 130, writes no
  failure log entry and saves no image

#### Scenario: Interrupt between VAE tiles
- **WHEN** the user presses Ctrl-C once after some tiles of a tiled VAE decode finished
- **THEN** the decoder stops before decoding the next tile, exits with code 130 and saves
  no partial image

#### Scenario: Interrupt during the last step
- **WHEN** Ctrl-C is pressed during the final denoising step, the last/only VAE tile, or a
  non-tiled VAE decode
- **THEN** the trailing checkpoint after that work still exits with code 130, saves no
  image and writes no success or failure log entry

#### Scenario: Single synchronous operation
- **WHEN** Ctrl-C is pressed during a synchronous download or one model forward
- **THEN** that operation is not interrupted; the stop happens at the next checkpoint, or
  immediately on a second press

### Requirement: Diagnostic logging
The run SHALL log at info level by default without timestamps or module targets, SHALL
include timestamps and targets when `--verbose` is given, and SHALL honor a `RUST_LOG`
environment filter when it is set.

#### Scenario: Verbose mode
- **WHEN** `etch --verbose` runs
- **THEN** log lines carry timestamps and module targets

#### Scenario: Environment filter
- **WHEN** `RUST_LOG=warn` is set
- **THEN** info-level progress messages are suppressed

#### Scenario: GGUF loader messages
- **WHEN** a GGUF file is loaded
- **THEN** the "Loading GGUF" / "GGUF loaded" messages are emitted through `tracing` at
  info level, follow `RUST_LOG`, and are not written directly to stdout
