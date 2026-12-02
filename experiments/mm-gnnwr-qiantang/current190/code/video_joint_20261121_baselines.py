"""Dormant, root-gated same-input controls for the new whole-facility VJ protocol."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time, time
from typing import Any

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def configurations(family: str) -> list[dict[str, Any]]:
    """Exactly13 candidate identities, ordered zero then12 positive settings."""
    if family == 'Ridge':
        specs = [dict(alpha=a) for a in (.01, .1, 1., 10.)];strengths = (.25, .5, 1.)
    elif family == 'HistGradientBoosting':
        specs = [dict(max_leaf_nodes=n, l2_regularization=l) for n in (7, 15, 31) for l in (0., 1.)];strengths = (.5, 1.)
    else:
        specs = [dict(max_features=m, min_samples_leaf=l) for m in (.5, 1.) for l in (5, 20, 60)];strengths = (.5, 1.)
    return [dict(index=0, strength=0., configuration=None)] + [dict(index=i + 1, strength=s, configuration=c) for i, (c, s) in enumerate((c, s) for c in specs for s in strengths)]


def run(bundle: Path, gate_path: Path, gate_sha: str) -> dict[str, Any]:
    """Fit only behind a separate CPU-fitting gate; never imported by CPU preparation."""
    from video_joint_20261121_runner import sha, read, dump
    if sha(gate_path) != gate_sha:
        raise PermissionError('Baseline gate SHA mismatch')
    gate = read(gate_path)
    if gate.get('authorized') is not True or gate.get('controller') != 'root' or gate.get('stage') != 'baselines' or not gate.get('not_before_unix', float('inf')) <= time() < gate.get('expires_unix', 0):
        raise PermissionError('Baseline scientific fitting is not authorized')
    if sha(bundle / 'REGISTRATION.json') != gate.get('registration_sha256') or sha(bundle / 'DATA_PACKAGE_MANIFEST.json') != gate.get('data_package_manifest_sha256'):
        raise PermissionError('Baseline root gate does not identify this exact data/code package')
    for file, digest in read(bundle / 'REGISTRATION.json')['portable_files_sha256'].items():
        if sha(bundle / file) != digest:
            raise PermissionError('Baseline portable source/input changed')
    if min(gate.get('max_CPU_seconds', 0), gate.get('max_wall_seconds', 0)) <= 0:
        raise PermissionError('Baseline compute ceilings missing')
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    started, cpu_started = perf_counter(), process_time();output = Path(gate['output_directory']).resolve()
    if bundle.resolve() not in output.parents:
        raise PermissionError('Baseline output must remain in the new bundle')
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = dict(status='STARTED', fitted_models=0, prediction_states=0)

    def budget() -> None:
        if time() >= gate['expires_unix'] or perf_counter() - started >= gate['max_wall_seconds'] or process_time() - cpu_started >= gate['max_CPU_seconds']:
            raise TimeoutError('Registered baseline budget reached; no implicit extension/retry')

    def data(layout: str, key: str, need_held: bool) -> dict[str, Any]:
        with np.load(bundle / 'prepared' / layout / (key + '.npz'), allow_pickle=False) as b:
            z = {k: b[k] for k in b.files if k != 'target_held' or need_held}
        interaction = (z['x2'][:, :, None] * z['anchor'][:, None, :-1]).reshape(1980, -1) * .25
        z['X'] = np.column_stack((z['x0'], z['x1'], z['x3'], z['x2'], interaction, z['media_coverage'], z['media_text'], z['media_photos'], z['media_video']))
        if z['X'].shape != (1980, 190):
            raise ValueError('Controls must use the same190-column information union')
        return z

    def predictions(z: dict[str, Any], family: str, seed: int, only_index: int | None = None) -> list[Any]:
        values = [];cache = {};train = z['train'];X = z['X'];y = z['residual_train']
        if family == 'Ridge':
            scaler = StandardScaler().fit(X[train]);X = scaler.transform(X)
        registered = configurations(family)
        for candidate in registered if only_index is None else [registered[only_index]]:
            budget();setting = candidate['configuration']
            if setting is None:
                delta = np.zeros(1980)
            else:
                identity = json.dumps(setting, sort_keys=True)
                if identity not in cache:
                    if family == 'Ridge':
                        estimator = Ridge(**setting)
                    elif family == 'HistGradientBoosting':
                        estimator = HistGradientBoostingRegressor(**setting, max_iter=150, learning_rate=.05, min_samples_leaf=20, early_stopping=False, random_state=seed)
                    else:
                        cls = RandomForestRegressor if family == 'RandomForest' else ExtraTreesRegressor
                        estimator = cls(**setting, n_estimators=150, n_jobs=2, random_state=seed)
                    cache[identity] = estimator.fit(X[train], y).predict(X);result['fitted_models'] += 1
                delta = candidate['strength'] * cache[identity]
            positive = np.maximum(z['prior'] + z['base'] + delta, 0)
            if not np.isfinite(positive).all() or positive.sum() <= 0:
                raise FloatingPointError('Invalid baseline allocation')
            values.append(positive * (100 / positive.sum()))
        return values

    try:
        with threadpool_limits(limits=2):
            for fold in read(bundle / 'prepared/folds.json'):
                for family in ('Ridge', 'HistGradientBoosting', 'RandomForest', 'ExtraTrees'):
                    destination = output / fold['layout'] / fold['prefix'] / family;destination.mkdir(parents=True)
                    for key in fold['inner_keys']:
                        z = data(fold['layout'], key, False)
                        candidates = predictions(z, family, 20261114)
                        np.savez_compressed(destination / (key + '_all13.npz'), predictions=np.stack(candidates), grid_id=z['grid_id'])
                    errors = []
                    for key in fold['inner_keys']:
                        z = data(fold['layout'], key, True)
                        with np.load(destination / (key + '_all13.npz'), allow_pickle=False) as stored:
                            errors.append(np.abs(stored['predictions'][:, z['held']] - z['target_held'][None, :]).mean(1))
                    mean = np.mean(errors, axis=0);selected = min(range(13), key=lambda i: (mean[i], i))
                    dump(destination / 'selection.json', dict(selected=configurations(family)[selected], inner_equal_region_MAE=mean.tolist()))
                    z = data(fold['layout'], fold['outer_key'], False)
                    seeds = (20261114, 20261214, 20261314) if family in ('RandomForest', 'ExtraTrees') else (20261114,)
                    for seed in seeds:
                        # Compute only the selected configuration: no outer candidate-score search.
                        candidate = configurations(family)[selected]
                        if selected == 0:
                            positive = np.maximum(z['prior'] + z['base'], 0);pred = positive * (100 / positive.sum())
                        else:
                            pred = predictions(z, family, seed, only_index=selected)[0]
                        np.savez_compressed(destination / f'outer_seed{seed}.npz', prediction=pred, grid_id=z['grid_id'])
                        result['prediction_states'] += 1
                    budget();dump(output / 'progress.json', {**result, 'elapsed_seconds': perf_counter() - started})
            if result['prediction_states'] != 272:
                raise RuntimeError('Incomplete control states; no complete result')
            budget();result['status'] = 'ALL272_CONTROL_STATES_DURABLE_OUTER_SCORES_NOT_REPORTED'
        return result
    except Exception as error:
        result.update(status='FAILED_REVIEW_REQUIRED_NO_RETRY', error=type(error).__name__ + ': ' + str(error));raise
    finally:
        result.update(wall_seconds=perf_counter() - started, CPU_seconds=process_time() - cpu_started, Torch_imported='torch' in __import__('sys').modules)
        dump(output / 'execution_receipt.json', result)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle', type=Path, required=True);p.add_argument('--gate', type=Path, required=True);p.add_argument('--gate-sha256', required=True);a = p.parse_args()
    print(json.dumps(run(a.bundle.resolve(), a.gate, a.gate_sha256), ensure_ascii=False))


if __name__ == '__main__':
    main()
