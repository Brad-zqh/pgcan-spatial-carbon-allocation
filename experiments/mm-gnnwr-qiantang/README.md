# MM-GNNWR Qiantang experiment code

Code-only companion for the current Qiantang industrial carbon-allocation study. This is a separate experiment folder from the repository's PGCAN project; it does not replace or rename that work.

## Included

- The frozen current-190 candidate model, its CUDA runner, input adapter, registered same-information baselines, and source snapshot.
- The deterministic score-replay script for saved predictions.
- The current supplementary-figure renderer and its evidence profiler.
- A source manifest with SHA-256 checksums for every included file.

## Excluded

No raw or derived datasets, ground-truth targets, prediction arrays, model weights/checkpoints, maps, satellite or facility media, manuscript files, Word-generation scripts, or PDFs are included. Third-party vendor implementations are excluded.

## Reproduction limits

The experiment runner requires the authorized 190-column input/fold bundle and a valid resource-backed CUDA execution gate. Neither is distributed here, so this folder alone cannot reproduce the reported estimates. Neural training must use a verified GPU environment; this code does not claim a CPU fallback. The score-replay utility additionally requires the frozen prediction archive and registered scoring inputs.

The figure renderer expects the corresponding authorized source tables under the project-root layout documented in its arguments. It does not recreate or alter manuscript files. Numerical findings should be taken from the cited manuscript and its audited result records, not inferred from this code-only snapshot.

## Main entry points

- `current190/code/video_joint_20261121_runner.py`: registered CUDA experiment runner.
- `current190/code/video_joint_20261121_model.py`: current multimodal spatial model and registered arms.
- `analysis/replay_frozen_scores.py`: deterministic scoring replay; no model fitting.
- `figures/render_supplement.py`: supplementary data-figure source.

This snapshot is shared for collaborator review. Check the source manifest before using or adapting the files.
