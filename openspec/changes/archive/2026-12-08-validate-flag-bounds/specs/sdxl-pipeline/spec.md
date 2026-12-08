## MODIFIED Requirements

### Requirement: Classifier-free guidance
`--guidance-scale` SHALL be finite, greater than 0.0 and at most 100.0, and SHALL default
to 7.5. When it is greater than 1.0, the UNet SHALL be evaluated on a batch of the
negative and positive prompts and the two predictions combined as
`uncond + scale × (cond − uncond)`. When it is 1.0 or lower, guidance SHALL be disabled,
the UNet SHALL be evaluated on a single batch, and `--uncond-prompt` SHALL have no effect.

#### Scenario: Guidance enabled
- **WHEN** `etch --model araminta --uncond-prompt blurry --guidance-scale 7.5` runs
- **THEN** both prompts are encoded and the denoiser prediction is combined with scale 7.5

#### Scenario: Guidance disabled
- **WHEN** `etch --model araminta --uncond-prompt blurry --guidance-scale 1.0` runs
- **THEN** only the positive prompt affects the result, and a warning states that
  `--uncond-prompt` has no effect

#### Scenario: Non-positive guidance
- **WHEN** `--guidance-scale 0` is given
- **THEN** the run aborts with an error stating the scale must be positive

#### Scenario: Non-finite guidance
- **WHEN** `--guidance-scale inf` is given
- **THEN** the run aborts with an error stating the scale must be finite and at most 100.0
