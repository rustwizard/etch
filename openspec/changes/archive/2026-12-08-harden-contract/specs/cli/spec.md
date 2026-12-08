## ADDED Requirements

### Requirement: CLI surface pinned by tests
The accepted long flag names, their default values and their enumerated values MUST be asserted by a unit test, so that renaming, removing, adding or re-defaulting a flag without updating the test fails `cargo test` instead of reaching users.

#### Scenario: Renaming an accepted flag fails the test
- **WHEN** an accepted long flag is renamed in `Args`
- **THEN** `cargo test` fails, and the assertion output names both the removed and the newly added flag

#### Scenario: Changing a default fails the test
- **WHEN** the default value of an accepted flag changes
- **THEN** `cargo test` fails, and the assertion output names the flag whose pin no longer matches

#### Scenario: Adding a flag requires an explicit pin update
- **WHEN** a new long flag is added to `Args` without updating the expected surface
- **THEN** `cargo test` fails, treating the unannounced flag addition the same as a removal

#### Scenario: Enum values are pinned with the flag
- **WHEN** a value of an enumerated flag is added, renamed or dropped
- **THEN** `cargo test` fails, and the assertion output names the flag and the value set that differs
