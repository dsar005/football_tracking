# Project Audit

Audit date: 2026-06-18

## Project Overview

This repository is a Python computer-vision project for football match analysis. Its original purpose is to read football match frames from Google Drive, detect players with YOLOv8, map detections onto a fixed 16x16 grid, and export CSV/JSON reports plus visualizations.

The repository has evolved into two overlapping systems:

- A legacy frame-to-grid pipeline in `main.py`, centered on Google Drive image ingestion, person detection, pixel-space grid mapping, CSV/JSON export, summary text, frame overlays, and heatmaps.
- A newer MVP analytics pipeline in `main_mvp.py`, intended to support video/frame input, player and ball detection, homography-based pitch mapping, multi-object tracking, optional ReID, event detection, tactical analytics, and structured JSON outputs.

The legacy pipeline appears closer to runnable. The MVP pipeline is currently inconsistent with its supporting modules and configuration; several imports or initializations are expected to fail before processing can begin.

Major features present or intended:

- Google Drive OAuth2/service-account image ingestion.
- Local frame directory processing.
- YOLOv8 person/player detection.
- YOLO sports-ball detection.
- Football-specific detection filtering and non-max suppression.
- 16x16 grid mapping in image coordinates.
- Homography/world-coordinate pitch mapping for FIFA pitch dimensions.
- ByteTrack-style multi-object tracking with Kalman filters.
- Separate Kalman ball tracking.
- Optional appearance ReID using OSNet or color histograms.
- Jersey color team clustering.
- Rule-based possession, pass, interception, shot, goal, and assist detection.
- Tactical analytics: Voronoi pitch control, formations, expected threat, pass networks.
- CSV/JSON exports, text summaries, heatmaps, annotated visualization frames.
- Query utility for exported match data.
- Setup, demo, and ad hoc verification scripts.

## Current Architecture

### Legacy Pipeline

`main.py` defines `FootballTracker`:

1. `DriveLoader` authenticates with Google Drive and lists/loads images.
2. `PlayerDetector` loads an Ultralytics YOLO model and detects person objects.
3. `GridMapper` resizes frames to 1280x720 and maps player centers to a 16x16 pixel grid.
4. Results are accumulated in memory.
5. Outputs are written under `results/visualizations`, `results/heatmaps`, `results/data`, and `results/reports`.

This pipeline supports streaming from Drive, saving Drive frames locally, and local-only frame processing. It does not provide a server, frontend, database, queue, or persistent job state.

### MVP Analytics Pipeline

`main_mvp.py` defines `FootballTrackingPipeline`:

1. Load frames from a video file or frame directory.
2. Detect players and ball with `PlayerDetector.detect_all`.
3. Estimate pitch homography with `PitchMapper`.
4. Track players and ball with `MultiObjectTracker`.
5. Optionally apply ReID through `ReIDAssociator`.
6. Convert player and ball positions into world coordinates and grid cells.
7. Detect events with `EventDetector`.
8. Compute tactical analytics with `TacticalAnalyzer`.
9. Export schema-based JSON through `SchemaExporter`.

However, this pipeline currently has hard interface issues:

- `main_mvp.py` calls `PitchMapper.estimate_homography(frame)`, but `PitchMapper.estimate_homography` requires `pixel_keypoints` and `world_keypoints`.
- `main_mvp.py` refers to `cfg.FPS`, but `config_enhanced.py` defines `FRAME_RATE`, not `FPS`.
- `tracker.py` refers to constants such as `TRACK_HIGH_THRESH`, `TRACK_MATCH_THRESH`, `KALMAN_Q_VELOCITY`, and `BALL_Q_POSITION`, none of which exist in `config_enhanced.py`.
- `event_detector.py` refers to constants such as `POSSESSION_STABILITY_FRAMES`, `PASS_TRAJECTORY_FRAMES`, `PASS_MAX_DISTANCE`, `PASS_MAX_DURATION`, `SHOT_MIN_INTERVAL`, and `ASSIST_TIME_WINDOW`, none of which exist in `config_enhanced.py`.
- `reid_extractor.py` refers to constants such as `REID_FEATURE_DIM`, `REID_GALLERY_SIZE`, and `REID_SWITCH_THRESHOLD`, while `config_enhanced.py` defines different names.
- Several functions expect NumPy arrays but are called with plain Python lists.

### Data Flow

Current data flow is file-oriented:

- Inputs: Google Drive image files, local image frames, or local video files.
- Intermediate state: in-memory Python dictionaries/lists.
- Outputs: local JSON, CSV, TXT, PNG, and JPG artifacts.

No external database or durable state store is used.

## Tech Stack

### Frontend

No frontend application is present. There is no web UI, SPA, component framework, or browser build tooling.

### Backend / Application Runtime

- Python scripts and CLI entry points.
- No HTTP API, background worker framework, or service layer.
- Main entry points: `main.py`, `main_mvp.py`, `demo.py`, `setup.py`, `query_match_data.py`, and test/demo scripts.

### AI / ML / Computer Vision

- Ultralytics YOLOv8 via `ultralytics`.
- PyTorch and TorchVision listed as core dependencies.
- OpenCV for image/video processing and visualization.
- NumPy/SciPy for numerical work.
- FilterPy for Kalman filters.
- scikit-learn KMeans for team color clustering.
- Optional `torchreid` for OSNet ReID.
- Matplotlib for heatmaps.

### Database

No database is present. Data is exported as JSON and CSV files under `results/data`.

### Cloud / External APIs

- Google Drive API through `google-api-python-client`.
- OAuth2 through `google-auth`, `google-auth-oauthlib`, and `google-auth-httplib2`.

### Deployment

No deployment infrastructure is present:

- No Dockerfile.
- No CI workflow.
- No packaging metadata beyond a setup helper script named `setup.py`.
- No environment template.
- No service process manager or cloud deployment config.

## Folder Structure Analysis

Current top-level structure:

- `main.py`: legacy Google Drive/local image player detection and grid export pipeline.
- `main_mvp.py`: intended full analytics pipeline for detection, tracking, events, tactical outputs.
- `detector.py`: YOLO loading, player detection, ball detection, filtering, team classification.
- `drive_loader.py`: Google Drive auth, listing, downloading, and in-memory image loading.
- `grid_mapper.py`: 1280x720 pixel-grid mapping and visualizations.
- `pitch_mapper.py`: homography and world/grid coordinate conversions; includes unused classical pitch detector.
- `tracker.py`: ByteTrack-style player tracking and ball Kalman tracker.
- `reid_extractor.py`: color-histogram fallback and optional OSNet ReID.
- `event_detector.py`: rule-based possession/pass/shot/goal/assist detectors.
- `tactical_analytics.py`: pitch control, formation detection, xT, pass network.
- `schemas.py`: JSON schema formatters/exporters.
- `query_match_data.py`: utility for querying exported match JSON.
- `config.py`: legacy pipeline configuration.
- `config_enhanced.py`: newer MVP configuration.
- `optimized_configs.py`: static recommended detection settings, generated by `optimization_guide.py`.
- `optimization_guide.py`: script that prints optimization guidance and rewrites `optimized_configs.py`.
- `demo.py`: synthetic demos for grid mapping, detection, heatmaps, and pipeline visualization.
- `setup.py`: environment setup helper, not a Python package setup file.
- `test_mvp_setup.py`, `test_enhanced_detection.py`: ad hoc verification/demo scripts, not pytest tests.
- `guide/`: documentation moved from root according to git status, currently untracked in this workspace.
- `results/`: generated output artifacts; should generally remain ignored and outside source control.
- `frames/`: local frame cache/input directory.
- `venv/`, `__pycache__/`: local environment/cache directories.
- `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`: local model weights.
- `credentials.json`, `token.json`: local Google OAuth credentials/token files.

Git status during audit showed root documentation files deleted and equivalent files present under `guide/` as untracked files. That indicates an in-progress docs reorganization.

Structural concerns:

- The repo is flat; core modules, scripts, tests, docs, generated outputs, credentials, model weights, and local runtime directories live side by side.
- There is no package namespace such as `football_tracking/`.
- Tests are not separated under a `tests/` directory.
- Runtime outputs and local assets are present in the workspace despite being ignored.
- The two configuration files are not clearly versioned by pipeline.
- The file named `setup.py` is a setup helper, not packaging metadata, which may confuse Python tooling.

## Code Quality Issues

### Broken MVP Configuration Contract

The most important quality issue is that `config_enhanced.py` and the MVP modules disagree on constant names. Examples:

- `tracker.py` expects `TRACK_HIGH_THRESH` and `TRACK_MATCH_THRESH`; config defines `TRACK_HIGH_CONF_THRESHOLD`, `TRACK_LOW_CONF_THRESHOLD`, and IoU thresholds.
- `tracker.py` expects `KALMAN_Q_*`, `KALMAN_R_MEASUREMENT`, and `KALMAN_P_*`; config defines broader `KALMAN_PROCESS_NOISE` and measurement values.
- `event_detector.py` expects `POSSESSION_STABILITY_FRAMES`; config defines `POSSESSION_STABILITY_WINDOW`.
- `event_detector.py` expects `PASS_MAX_DURATION`; config defines `PASS_MAX_DURATION_FRAMES`.
- `reid_extractor.py` expects `REID_FEATURE_DIM`; config defines `REID_EMBEDDING_DIM`.
- `main_mvp.py` expects `FPS`; config defines `FRAME_RATE`.

This makes the advertised MVP pipeline unreliable and likely unrunnable.

### Broken Interfaces Between Modules

Several call sites do not match function signatures or expected data types:

- `main_mvp.py` calls `PitchMapper.estimate_homography(frame)`, but the method expects keypoint arrays.
- `PitchMapper.pixel_to_world` and `world_to_grid` expect NumPy arrays, while `main_mvp.py` and `test_mvp_setup.py` sometimes pass lists or single coordinate pairs.
- `PitchMapper.pixel_to_world` returns zero coordinates when no homography exists, but callers treat `None` as the failure state.
- `detect_pitch_classical` exists but is not integrated into `PitchMapper.estimate_homography` or `main_mvp.py`.

### Duplicate Code

Duplicated or overlapping logic appears in several places:

- `config.py` and `config_enhanced.py` duplicate many concepts: grid size, frame/pitch dimensions, Drive settings, output directories, model paths, logging, thresholds.
- `main.py` and `main_mvp.py` both create output subdirectories and orchestrate detection/output pipelines.
- `README.md`, `guide/README_GITHUB.md`, `guide/README_MVP.md`, `guide/QUICKSTART.md`, and `guide/MVP_COMPLETE.md` contain overlapping setup, architecture, output, performance, and roadmap content.
- `optimization_guide.py` embeds the full contents of `optimized_configs.py` as a string and can regenerate it.
- Demo/test scripts repeatedly create synthetic frames, instantiate detectors, and write visualizations.

### Dead or Underused Code

Likely dead or disconnected code:

- `pitch_mapper.detect_pitch_classical` is not called by the MVP pipeline.
- `DriveLoader.download_images_from_folder` and `process_images_from_folder` are not used by the main pipelines, except in embedded example text.
- `optimized_configs.py` is not imported by application code.
- `optimization_guide.py` is a documentation generator/helper rather than part of runtime.
- `reorganize_results.py` is a one-off migration utility.
- Many `if __name__ == "__main__"` blocks provide isolated smoke tests but are not connected to a real test runner.

### Unused Files / Generated Artifacts

Files and directories that appear unused by runtime or should not live in the working tree as source:

- `results/` contains generated CSV/JSON/TXT/PNG/JPG artifacts.
- `frames/` appears to be a runtime input/cache directory.
- `venv/` and `__pycache__/` are local environment/cache artifacts.
- `yolov8n.pt`, `yolov8s.pt`, and `yolov8m.pt` are large model weights in the workspace.
- `credentials.json` and `token.json` are local secrets and should not be present in a shared repo workspace.
- Root docs shown as deleted in git status while `guide/` equivalents are untracked, suggesting incomplete cleanup.

### Unused or Optional Dependencies

Direct source imports suggest these dependencies are currently unused or only aspirational:

- `pandas`
- `pyyaml`
- `seaborn`
- `networkx`
- `motmetrics`
- `lap`
- `torchvision` as a direct import

Dependencies that are optional/dynamic:

- `torchreid` is imported only inside the optional OSNet path.
- `scikit-learn` is imported dynamically for jersey color clustering.

The project has no separate runtime/dev dependency split. There are also no pinned exact versions or lockfile, so installs are not reproducible.

### Error Handling and Observability

- Most modules use `print` statements rather than structured logging.
- Broad `except Exception` blocks frequently swallow errors and continue, which can hide broken processing.
- `main.py` imports `logging` but does not use it.
- There is no consistent error model, retry policy, or failure summary across modules.
- No test report or CI status is available.

### Testing Gaps

- Test scripts are executable demos, not a pytest/unittest suite.
- Tests instantiate YOLO models and may require heavy downloads or GPU, making them slow and environment-dependent.
- Static interface mismatches are not caught by tests.
- There are no unit tests for core pure logic such as grid mapping, schema formatting, event rules, or configuration validation.
- There are no regression fixtures or small sample input/output snapshots.

## Security Issues

### Local Credentials and Token Files

`credentials.json` and `token.json` are present in the workspace. The scan found an OAuth client secret and refresh/access token content. Even if ignored by git, these files are sensitive and should be treated as compromised if the repository or workspace has been shared.

Recommended actions:

- Revoke/rotate the Google OAuth client secret and refresh token.
- Remove local secret files from the repository workspace when not actively needed.
- Use `.env` or an external secret store with documented setup.
- Add `credentials.example.json` or setup docs instead of real credentials.

### Generated Data May Contain Sensitive Match Footage

The `results/visualizations` images and exported JSON/CSV may contain player footage, coordinates, and match-derived analytics. These should be treated as sensitive data if sourced from real matches.

### Supply Chain / Dependency Risk

- `requirements.txt` uses broad `>=` ranges and no lockfile.
- `setup.py` upgrades pip and installs packages directly through subprocess.
- YOLO model weights are loaded from local paths without checksum verification.
- No dependency vulnerability scanning or license review is configured.

### OAuth Flow and File Permissions

`DriveLoader` writes OAuth tokens to `token.json` in the project root. There is no permission hardening, encryption, or configurable secure token location.

### Input Validation

- Drive folder IDs, source paths, output directories, and model names are minimally validated.
- Arbitrary output paths can be provided via CLI, so accidental writes outside expected project output folders are possible.
- File processing assumes trusted local/Drive inputs.

## Scalability Issues

- `main_mvp.py` loads all video frames into memory before processing, which will not scale to full matches.
- Outputs are accumulated in memory before export.
- Drive downloads/loads are serial; `MAX_CONCURRENT_DOWNLOADS` exists in config but is not implemented.
- No checkpointing or resume support exists for long jobs.
- Visualization output can generate thousands of images and large disk usage.
- Test-time augmentation and multi-scale inference improve recall but can multiply processing cost.
- No batching is implemented despite `BATCH_PROCESSING` and `NUM_WORKERS` config values.
- No GPU/CPU selection is consistently wired through all components.
- JSON export writes large monolithic files, which becomes difficult for long videos or repeated analyses.
- Event and tactical analytics use heuristic rules that may need calibration and validation against labeled data before scaling to real match analysis.

## Documentation Issues

The repository has extensive documentation, but it is out of sync with code:

- `guide/MVP_COMPLETE.md` says the MVP is ready for deployment, but the MVP code has broken config and interface contracts.
- `README.md` describes the legacy Drive/grid pipeline, while `guide/` docs describe the newer MVP analytics pipeline.
- The docs do not clearly state which pipeline is currently supported.
- Output paths in docs vary between legacy outputs and MVP schema outputs.
- No documented known issues or limitations reflect the current broken MVP state.
- No API reference exists for module interfaces.
- No architecture decision records explain why both pixel-grid and homography/world-grid approaches coexist.
- No environment variable or secret-management guide exists.
- No reproducible setup instructions with pinned versions or lockfile are provided.
- No CI/testing instructions beyond ad hoc scripts.
- No deployment guide exists despite deployment-ready language.

## Recommended Improvements

### Priority 0: Security Cleanup

1. Revoke and rotate the Google OAuth client secret and refresh token found in the workspace.
2. Remove `credentials.json` and `token.json` from local shared copies and ensure they were never committed.
3. Add `credentials.example.json` and an environment-based credentials guide.
4. Treat `results/` footage/exports as sensitive data and keep it out of source control.

### Priority 1: Restore MVP Runtime Correctness

1. Decide whether `config_enhanced.py` or the module references are canonical.
2. Rename or alias missing config constants consistently.
3. Fix `PitchMapper` integration: either implement automatic pitch keypoint detection or require explicit keypoints.
4. Normalize coordinate APIs so `pixel_to_world` and `world_to_grid` accept documented shapes and return documented failure states.
5. Run import/smoke tests for `main_mvp.py`, `tracker.py`, `event_detector.py`, and `reid_extractor.py`.

### Priority 2: Clarify Product Surface

1. Choose the primary supported entry point: legacy `main.py`, MVP `main_mvp.py`, or both.
2. Document the status of each pipeline.
3. Move experimental scripts into `examples/` or `tools/`.
4. Move tests into `tests/`.
5. Convert the project into a package layout, for example `src/football_tracking/`.

### Priority 3: Testing and CI

1. Add pytest tests for pure functions and schema formatting.
2. Add lightweight fixtures that do not require model downloads.
3. Add a smoke test that imports every module.
4. Add a small end-to-end test with mocked detector outputs.
5. Add CI to run linting, import checks, and unit tests.

### Priority 4: Dependency and Artifact Hygiene

1. Remove unused dependencies or move them to optional extras.
2. Split runtime, dev, and optional ML/GPU dependencies.
3. Pin versions or add a lockfile.
4. Keep model weights out of the repository and document download/checksum steps.
5. Keep generated `results/` and local `frames/` out of source control.

### Priority 5: Maintainability

1. Replace print-heavy logging with Python `logging`.
2. Use dataclasses or typed models for detections, tracks, events, and frame outputs.
3. Centralize output directory creation and schema export.
4. Remove duplicated config and docs.
5. Add validation for CLI arguments and config values.
6. Make error handling explicit: recoverable frame errors versus fatal configuration errors.

### Priority 6: Scalability

1. Stream video frames instead of loading all frames into memory.
2. Write large JSONL or chunked outputs for long matches.
3. Add resume/checkpoint support.
4. Implement configurable batching where supported by YOLO.
5. Add optional parallel Drive download/loading.
6. Add run metadata and performance summaries for each analysis job.

### Priority 7: Documentation Refresh

1. Create one canonical README that identifies stable versus experimental features.
2. Add a `docs/architecture.md` with module responsibilities and data flow.
3. Add `docs/configuration.md` explaining all config constants.
4. Add `docs/security.md` for credentials, tokens, and data privacy.
5. Add `docs/testing.md` with fast tests and model-dependent tests separated.
6. Update or remove deployment-ready claims until a runnable deployment path exists.

