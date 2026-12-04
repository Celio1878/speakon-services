# Contributing to SpeakOn Services

1. **Branching:** Branch from `develop`. Never push directly to `main`.
2. **Conventional Commits:** Prefix commits with `feat(speakon-services):`, `fix(speakon-services):`, `chore(speakon-infra):`, etc.
3. **Security Gate:** Never commit `.env`, keys, SQLite databases, audio fixtures, or third-party corpora. Run `gitleaks detect --redact` before pushing.
4. **Quality Gates:** Ensure `ruff`, `mypy`, `pytest -m "not gpu"`, and `scripts/export_openapi.py --check` pass before opening a PR.
5. **License:** Contributions are licensed under the Apache License, Version 2.0.
