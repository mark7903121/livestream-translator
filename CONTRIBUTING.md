# Contributing

Run tests before submitting:

- Python: `.venv/bin/python tests/test_*.py` (each file)
- JS: `node tests/test_*.mjs` (each file)

Glossary rule: `backend/glossary.json` is the single source; mirror changes in `extension/glossary.js` (pre entries before extension_only). Tests enforce consistency.
