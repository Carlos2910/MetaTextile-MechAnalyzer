# GitHub Readiness Report (Jan 9, 2026)

This report summarizes what’s already in good shape and what is still needed to make this repository a clean, legible, “GitHub-ready” project.

## Executive summary

Status: **mostly ready**.

Key remaining items are primarily **repo hygiene and community / metadata**:

- Ensure the shipped `data/example/` case is actually trackable (fixed by updating `.gitignore`).
- Remove any generated output folders at repo root (done: removed `results_analysis_2/` at root).
- Fill in the remaining placeholder repository URL in the citation section.
- Add standard GitHub “community health” files (recommended).
- (If you plan to publish to PyPI) add standard `pyproject.toml` metadata fields.

## What’s already good

- **Project structure is clear** (`src/` layout, `scripts/` entrypoints, `configs/` vs `data/` separation).
- **Documentation is centralized and indexed** from the root `README.md`.
- **Legacy pipeline READMEs removed**; only the authoritative pipeline docs remain.
- **Tests are documented** (see `tests/README-tests.md`).
- **CI exists** (`.github/workflows/ci.yml`) and runs `pytest -q`.
- **Integration test is non-mutating** (runs outputs into temp folder).

## Blocking / high-priority items

### 1) Initialize git and set up the GitHub remote

This folder currently is **not** a git repository (no `.git/`). To publish on GitHub, you still need:

```bash
git init
git add .
git commit -m "Initial commit"
# then add remote (example)
git remote add origin https://github.com/<org>/<repo>.git
git push -u origin main
```

If you already have a GitHub repo created, use its actual URL.

### 2) Citation URL placeholder

`README.md` still contains `<REPOSITORY_URL>` placeholders in the Citation section.

Update those to the actual GitHub URL once the repository exists.

## Repo hygiene items (recommended)

### 3) `.gitignore` policy vs shipped example dataset

This repo ships `data/example/` for documentation + integration testing.

- Previously, `.gitignore` ignored **all** of `data/**`, which would prevent `data/example/` from being committed.
- This is now fixed by explicitly un-ignoring `data/example/**`.

Recommendation:
- Keep the rule as-is: ignore most data, track only `data/example/`.

### 4) Add GitHub “community health” files

Recommended additions at repo root (or `.github/`):

- `CONTRIBUTING.md`
  - How to propose changes, run tests, style expectations, how to add datasets/configs.
- `CODE_OF_CONDUCT.md`
  - Use the standard Contributor Covenant.
- `SECURITY.md`
  - How to report vulnerabilities.

These are not strictly required, but strongly improve GitHub legibility.

### 5) Expand CI matrix (optional but valuable)

CI currently runs on Python 3.11 only.

If you intend to support `requires-python = ">=3.9"`, consider running CI on a matrix:

- 3.9, 3.10, 3.11, 3.12

This catches compatibility issues early.

## Packaging and metadata (optional; depends on your goals)

If you plan to publish this as a package or want better metadata on GitHub:

- Add `license = { file = "LICENSE" }` to `pyproject.toml`
- Add `authors = [...]` (or maintainers)
- Add `urls = { Repository = "...", Documentation = "..." }`
- Add `classifiers` (Python versions, license, intended audience)
- Consider `[project.scripts]` so users can run `metatextile-plot` / `metatextile-analyze` rather than `python scripts/...`.

None of these are required for a research repo, but they increase professionalism.

## Documentation consistency checks

Current docs are coherent and mostly consistent.

Remaining small checks:

- Ensure all docs that mention data policy acknowledge the shipped `data/example/` case.
- Ensure `tests/README-tests.md` is linked from the main index (it is).

## Suggested final checklist before publishing

- [ ] Create GitHub repo, decide on final repo name.
- [ ] Replace `<REPOSITORY_URL>` placeholders in `README.md`.
- [ ] Add `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md` (recommended).
- [ ] Decide whether `data/example/` stays in-repo long-term (recommended: yes).
- [ ] Confirm CI passes on GitHub Actions.
- [ ] Tag the first release (optional): `v0.1.0`.

