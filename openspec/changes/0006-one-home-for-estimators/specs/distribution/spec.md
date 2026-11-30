# Distribution

## ADDED Requirements

### Requirement: The package is named pyeconometrics

The distribution, the import package and the console command SHALL all be `pyeconometrics`.

#### Scenario: One name everywhere
- **WHEN** the built wheel is installed in a clean environment
- **THEN** `pip show pyeconometrics` SHALL succeed, `import pyeconometrics` SHALL succeed, and
  `pyeconometrics --version` SHALL print the version

#### Scenario: The old name is gone outside history
- **WHEN** the repository is searched for `csuf-fullerton` and `csuf_fullerton`
- **THEN** matches SHALL appear only in `CHANGELOG.md`, `openspec/changes/` and the allow-list
  the test names

### Requirement: Optional panel extra

Estimators that need `linearmodels` SHALL be installable through the `panel` extra, and the base
install SHALL work without it.

#### Scenario: Extra is declared
- **WHEN** the built wheel's metadata is read
- **THEN** it SHALL declare an extra named `panel` that requires `linearmodels`

#### Scenario: Missing extra gives a fix
- **WHEN** `fit_panel` is called and `linearmodels` is not installed
- **THEN** it SHALL raise an error whose message contains `pyeconometrics[panel]`

### Requirement: Declared public surface

The package SHALL document the modules other projects may import, and CI SHALL fail when a
public name disappears without a major version increase.

#### Scenario: Snapshot matches the code
- **WHEN** the public-surface test runs
- **THEN** the public names of every module listed in `docs/PUBLIC_API.md` SHALL equal the committed snapshot

#### Scenario: Removal needs a major version
- **WHEN** a name in the snapshot is missing from the code and the major version has not increased
- **THEN** the test SHALL fail and name the missing item

### Requirement: Project metadata names this repository

The project URLs and changelog links SHALL point at `github.com/espin086/econometrics`.

#### Scenario: URLs
- **WHEN** `pyproject.toml` is read
- **THEN** every `project.urls` value SHALL start with `https://github.com/espin086/econometrics`

### Requirement: GitHub release without an index publish

The release workflow SHALL offer a `github` target that runs the CI gate, builds the
distributions, and creates the tag and GitHub release without publishing to an index or a
container registry.

#### Scenario: Publish jobs are skipped
- **WHEN** the workflow's job conditions are evaluated for target `github`
- **THEN** the PyPI and image jobs SHALL be skipped and the release job SHALL run

### Requirement: Consumers are tracked

The repository SHALL list each downstream project, the tag it should pin, the copy it deletes
and the issue that tracks the replacement.

#### Scenario: Every consumer names an issue
- **WHEN** `docs/CONSUMERS.md` is parsed
- **THEN** every consumer row SHALL contain an issue link and a version tag that exists in `CHANGELOG.md`
