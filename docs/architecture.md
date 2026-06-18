# Repository Architecture

This repository now follows a modular, scalable layout with clear separation of concerns.

## Top-level modules

- `src/` - application source code
- `tests/` - test scripts
- `scripts/` - operational and demo scripts
- `docs/` - documentation and guides
- `frontend/` - frontend placeholder module
- `backend/` - backend placeholder module
- `database/` - database placeholder module
- `public/` - public/static assets

## Source layout (`src/`)

- `src/api/` - entrypoints and orchestration (`main.py`, `main_mvp.py`)
- `src/ml/` - ML/detection/tracking/analytics modules
- `src/services/` - external integrations and service-layer logic
- `src/utils/` - shared utility logic
- `src/config/` - runtime and model configuration
- `src/types/` - schema/type definitions
- `src/components/`, `src/features/`, `src/hooks/`, `src/lib/`, `src/constants/` - reserved scalable extension points

## Migration and compatibility

Core modules were moved from repository root into `src/`, `tests/`, and `scripts/`.

To avoid breaking existing workflows (`python main.py`, `python test_mvp_setup.py`, etc.), lightweight root compatibility wrappers were kept. These wrappers forward imports/execution to the new canonical module locations.

## Notes

- Existing docs from `guide/` were moved into `docs/guides/`.
- Internal imports were updated to use `src.*` paths in moved modules.
- Package markers (`__init__.py`) were added under `src/` for package-based imports.
