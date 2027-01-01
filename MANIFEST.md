# Repository Manifest

## Included

- `testgenrl/`
- `scripts/`
- `tests/`
- `configs/`
- `data/`
- `models/full_dataset/`
- `results/full_dataset/`
- `dqn_eval/` (held-out evaluation)
- `paper_tables/full_dataset/`

## Excluded

- `keys/`: credentials.
- `.venv/`, `node_modules/`, `__pycache__/`, `.pytest_cache/`: local tooling/cache directories.
- `runs/full_dataset/**/.llm_cache/`: live provider response caches.

## Notes

The repository keeps the final replay-only logs and derived tables. Rebuilding provider caches requires provider credentials.
