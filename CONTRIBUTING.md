# Contributing to Semantic Mirror

Thanks for helping improve this project.

1. Open a focused issue or pull request describing the problem and expected result.
2. Work on a separate branch; keep functional and documentation changes easy to review.
3. Run the documented checks before opening the PR.

```bash
uv sync --locked
uv run pytest -q tests/test_semantic_mirror.py::test_diff_marks_changed_units_and_preserves_context tests/test_semantic_mirror.py::test_syntax_error_file_gets_explicit_unsupported_reason tests/test_semantic_mirror.py::test_golden_fixture_covers_control_effects_exceptions_and_ml_training
```

CI deliberately covers deterministic local diff/unsupported-syntax/golden-fixture checks. The complete suite can be run with `uv run pytest` for broader work. Optional provider calls and GPU training are outside routine CI.

Use a small synthetic or public, redistributable example in reports. Do not commit credentials, private source documents, local configuration, generated model weights, or unrelated artifacts. For a proposed new dependency or resource, explain its purpose and license.

Describe the check you ran, include its output or a reproducible command, and disclose untested paths. Tests should not require live credentials or expensive model training in routine CI. Update documentation when a user-facing behavior changes.
