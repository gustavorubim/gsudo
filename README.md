# Semantic Mirror (gsudo)

A CLI-first research prototype that turns a Python repository into an evidence-backed, path-preserving semantic mirror: reviewable Markdown and machine-readable JSON describing what the source does. Each claim links to source spans.

## What it does

- Generates repository and Git-revision mirrors, preserving paths and symbols.
- Extracts Python behavior, control flow, state mutations and Data/ML-specific details.
- Scores generated claims with deterministic validation and exposes uncertainty.
- Produces reviewer packs, corpus/dataset samples and training preparation artifacts for research.

The intended research outcome is faithful semantic IR for code review. Raw model-output quality and timed human-review usefulness remain open research gates; this is not a finished model product.

## Quick start

Requires Python 3.11 or newer and the `uv` package manager. From the repository root:

```bash
uv sync --locked
uv run pytest
```

Build and score a mirror of a local sample Python repository, replacing the placeholder paths:

```bash
uv run semantic-mirror build ./sample-repo --out ./sample-mirror --profile data_ml --zoom L4
uv run semantic-mirror score ./sample-mirror --repo ./sample-repo
```

The source directory is the input; use a separate output directory. See the [detailed reference](docs/reference.md) for sample output, architecture, command map, diff reviews, evaluation and optional training. Provider keys are needed only for optional live teacher/critic execution. Routine validation runs without those paths.

## Repository

- [Core package](src/semantic_mirror/)
- [Tests](tests/)
- [Detailed reference](docs/reference.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

The repository does not currently declare a software license. Verify reuse and redistribution rights before using the source outside permitted contexts.
