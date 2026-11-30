# Releasing

Releases are version-gated pushes to `main`. There is no release branch and no manual upload.

## Every release

1. Bump `__version__` in `src/econometrics/__about__.py` (SemVer: `1.2.3`, `1.2.3rc1`,
   `1.2.3.dev0`).
2. In `CHANGELOG.md`, rename `## [Unreleased]` to `## [1.2.3] - YYYY-MM-DD`, add a fresh empty
   `[Unreleased]` above it, update the link refs at the bottom.
3. Open the PR with title `release: v1.2.3`. The PR gate checks the CHANGELOG section exists.
4. Merge. `release.yml` runs: `decide` (does the GitHub release `v1.2.3` exist?) then `verify`
   (full CI) then `build` then `github-release`, which creates the tag and the GitHub release
   with the wheel and sdist attached.

Nothing releases twice: a tag is not moved, so the `decide` job is the idempotency key. This
target, `github`, is the default for pushes to `main` and needs no setup and no arming.

## Installing a release

The package is not on PyPI. The name `econometrics` there belongs to an unrelated project, so
`pip install econometrics` installs someone else's code. Install a tag from this repository:

```
pip install "econometrics @ git+https://github.com/espin086/econometrics@v1.2.3"
pip install "econometrics[panel] @ git+https://github.com/espin086/econometrics@v1.2.3"
```

Other projects pin an exact tag the same way in their requirements. A project that publishes
to PyPI cannot list a git URL in its own package metadata (PyPI rejects the upload), so it
either keeps this line in a requirements file or waits for the PyPI release below.

## Publishing to PyPI (not available yet, issue #22)

`Actions > Release > Run workflow` also offers `testpypi` and `pypi`. Both are refused by
`.github/scripts/check_release.py` while `INDEX_NAME_IS_OURS` is false. To enable them, choose
a distribution name this project can own on PyPI, set it as `project.name` in `pyproject.toml`
(the import package stays `econometrics`), update the wheel and sdist file names asserted in
`release.yml`, do the setup below, and set `INDEX_NAME_IS_OURS = True`. The `pypi` target then
runs `publish-pypi` and `publish-image` before `github-release`.

## One-time setup for the PyPI targets

1. **PyPI Trusted Publishing.** On pypi.org add a pending publisher: project = your dist name,
   owner = your GitHub owner, repo = your repo, workflow `release.yml`, environment `pypi`.
   Repeat on test.pypi.org with environment `testpypi`.
2. **GitHub environments.** Settings > Environments: create `pypi` and `testpypi`. Add yourself
   as a required reviewer on `pypi` if you want a manual approval step.
3. **Docker Hub.** Add repo or org secrets `DOCKERHUB_USERNAME` / `DOCKERHUB_TOKEN`, and set
   `IMAGE_NAME` in `release.yml`. GHCR needs nothing; it uses the workflow's own permission.
4. **Arm it.** Repo variable `RELEASE_ENABLED=true`. Until then the `pypi` target logs
   "not armed" and publishes nothing. `testpypi` ignores the arm switch. The `github` target
   does not use it.
5. **Claude review.** Repo (or org) secret `ANTHROPIC_API_KEY`, and the `claude` GitHub App
   installed on the repo or owner.
6. **CodeQL (optional).** Private repos need GitHub Advanced Security for code scanning.
   The CodeQL workflow skips itself unless the repo is public or the repo variable
   `CODEQL_ENABLED=true`. gitleaks, pip-audit, Trivy and ruff `S` rules run regardless.
7. **Ruleset.** `scripts/apply-ruleset.sh` applies the same branch rules this template uses:
   PRs required on `main`, no approvals required, `All checks passed` + `PR gates` required,
   no force push, no deletion.

## Dry run

`python .github/scripts/check_release.py` prints what the next push to `main` would release.
Once the PyPI targets are enabled, `Actions > Release > Run workflow > testpypi` publishes
the current version to TestPyPI without touching PyPI, Docker Hub or the GitHub release.

## Shipping past an unfixable advisory

`pip-audit` and Trivy block on known vulnerabilities. If a transitive advisory has no fix,
add `--ignore-vuln <ID>` (pip-audit) or a `.trivyignore` entry with a comment naming the
advisory and the date you will revisit it. Record the decision in an OpenSpec change.
