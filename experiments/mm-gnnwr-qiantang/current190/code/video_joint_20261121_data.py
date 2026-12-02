"""Rebuild raw inputs and facility-exclusive folds; never import a neural runtime."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import ast
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'Video_joint_20261121'
PILOT = ROOT / 'Multimodal_pilot'
ACTIVITY_ROOT = PILOT / 'activity_residual_20261114'
OLD_MEDIA = ACTIVITY_ROOT / 'paired_fusion_20261118'
INTAKE = PILOT / 'public_media_2025/verified_intake_20261118'
MANIFEST = ROOT.parent / 'nature_visuals_20261020/source_data/Benchmark_cell_manifest.csv'
PREDICTORS = ('enterprise_poi_density', 'industrial_poi_density', 'floor_area_proxy', 'road_density_km_per_km2')
SPECTRAL = ('s2_mean_red', 's2_mean_green', 's2_mean_blue', 's2_mean_nir', 's2_mean_swir16', 's2_mean_ndvi', 's2_mean_ndbi', 's2_mean_mndwi')
MODALITIES = ('text', 'photos', 'video')
MOTION = ('local_motion_median', 'local_motion_p90', 'fraction_above_1px')
BANDWIDTHS = (0.10, 0.25, 0.50, 0.90)
BANKS = {k: ACTIVITY_ROOT / ('north_south/four_zones.npz' if k == 'north_south' else k + '.npz') for k in ('four_zones', 'nine_blocks', 'north_south')}
SOURCE_FILES: set[Path] = set()


def fingerprint(path: Path) -> str:
    """Hash file bytes without loading video or model weights into a runtime."""
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    SOURCE_FILES.add(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    SOURCE_FILES.add(path)
    return pd.read_csv(path, **kwargs)


def publish_json(path: Path, value: Any) -> None:
    """Atomic publication restricted to the new bundle."""
    if BUNDLE.resolve() not in path.resolve().parents:
        raise ValueError('Output must remain in Video_joint_20261121')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def raw_inputs() -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Load actual raw structural/S2/POI fields, without reversing clipped banks."""
    frame = read_csv(MANIFEST)
    predictors = read_csv(MANIFEST.parent / 'predictors_only.csv', usecols=['grid_id', *PREDICTORS])
    frame = frame.merge(predictors, on='grid_id', validate='1:1').sort_values('grid_id').reset_index(drop=True)
    if len(frame) != 1980 or not frame.grid_id.is_unique:
        raise ValueError('Wrong grid identities')
    poi_path = PILOT / '20261113_数据复核/poi_text_catalog.csv'
    poi = read_csv(poi_path)
    if poi.poi_id.duplicated().any() or not poi.grid_id.isin(frame.grid_id).all():
        raise ValueError('POI identity mismatch')
    original = (ROOT / 'Analysis/pack_mm_gnnwr_activity.py').read_text(encoding='utf-8-sig')
    SOURCE_FILES.add(ROOT / 'Analysis/pack_mm_gnnwr_activity.py')
    terms = ast.literal_eval(next(n.value for n in ast.parse(original).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ACTIVITY' for t in n.targets)))
    text = poi[['name', 'industry', 'subindustry']].fillna('').agg(' '.join, axis=1)
    flags = pd.DataFrame({k: text.str.contains(v, regex=True) for k, v in terms.items()})
    counts = flags.groupby(poi.grid_id).sum().reindex(frame.grid_id, fill_value=0)
    total = poi.groupby('grid_id').size().reindex(frame.grid_id, fill_value=0).to_numpy()
    activity = np.column_stack((np.log1p(counts), counts.to_numpy() / (total[:, None] + 2)))
    scenes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    paths = [PILOT / 'grid_image_text_features.csv', *sorted((PILOT / '20261113_数据复核/sentinel2').glob('*/grid_image_text_features.csv'))]
    for path in paths:
        date = read_json(path.parent / 'pilot_provenance.json')['datetime'][:10]
        table = read_csv(path).set_index('grid_id').reindex(frame.grid_id)
        present = table.has_s2.to_numpy(bool) & np.isfinite(table[list(SPECTRAL)]).all(axis=1).to_numpy()
        scenes[date] = table[list(SPECTRAL)].to_numpy(), present
    if sorted(scenes) != ['2025-03-20', '2025-06-28', '2025-08-20', '2025-12-18']:
        raise ValueError('Four acquisition identities changed')
    values, supports = zip(*(scenes[k] for k in sorted(scenes)), strict=True)
    prior = frame.prior_share.to_numpy() * (100 / frame.prior_share.sum())
    raw = dict(grid_id=frame.grid_id.to_numpy(dtype=str), prior=prior, target=100 * frame.target_share.to_numpy(),
               structure=np.column_stack((np.log1p(frame[list(PREDICTORS)]), 100 * frame.prior_share)),
               coverage=np.column_stack((total > 0, np.log1p(total), *supports)),
               optical=np.column_stack(values), optical_support=np.column_stack([np.repeat(m[:, None], 8, axis=1) for m in supports]),
               activity=activity, text_present=total > 0)
    raw['xy'] = np.column_stack(Transformer.from_crs(4326, 32651, always_xy=True).transform(frame.center_lon, frame.center_lat))
    for name in ('prior', 'target', 'structure', 'coverage', 'activity', 'xy'):
        if not np.isfinite(raw[name]).all():
            raise ValueError(f'Nonfinite raw {name}')
    return raw, poi


def media_inputs(index: pd.Index, poi: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[int]]]:
    """Recompose cached evidence with exact pure source functions; never decode/write old files."""
    archive_receipt = read_json(OLD_MEDIA / 'inputs.json')
    for name, expected in archive_receipt['sha256'].items():
        path = Path(name);SOURCE_FILES.add(path)
        if fingerprint(path) != expected:
            raise ValueError('Archived media input changed: ' + path.name)
    read_json(OLD_MEDIA / 'new_evidence_provenance.json')
    source_paths = dict(locations=PILOT / 'media_geolocation/media_locations.csv', ledger=PILOT / 'social_media_fusion_20261113/media_inputs.csv', text=PILOT / 'social_media_fusion_20261113/grid_social_features.csv', visual=PILOT / 'spatial_model_benchmark_20261114/photo_video_features.csv')
    review = ACTIVITY_ROOT / 'social_media_scene_followup_20261115/scene_review.csv'
    SOURCE_FILES.update([*source_paths.values(), review])
    spec = importlib.util.spec_from_file_location('video_joint_media_source', BUNDLE / 'source_snapshot/media_primitives.py')
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    module.np, module.pd, module.SOURCES, module.REVIEW = np, pd, source_paths, review
    module.CUES = ('production', 'cargo', 'exhibit', 'frontage')
    module.BASIC = MODALITIES
    coverage, content, available, sites, _ = module.load_media(index)
    content = {k: v.copy() for k, v in content.items()}
    available = {k: v.copy() for k, v in available.items()}
    motion = read_csv(ACTIVITY_ROOT / 'strict_video_motion_20261118/motion_by_facility.csv').set_index('site')[list(MOTION)]
    dynamic = np.zeros((len(index), 3))
    for site, row in motion.iterrows():
        ix = sites[site]
        dynamic[ix[available['video'][ix]]] = row.to_numpy()
    extra = np.zeros((len(index), 2))
    poi_index = poi.set_index('poi_id')
    for site, poi_id, grid in [('ferrero', 'B0FFG4DKQI', 'G021_035'), ('becheery_2025', 'B0FFI5L8VS', 'G011_060')]:
        if poi_index.loc[poi_id, 'grid_id'] != grid:
            raise ValueError('Public media anchor changed')
        pos = index.get_loc(grid)
        if any(pos in cells and key != site for key, cells in sites.items()):
            raise ValueError('Public media facility overlap')
        sites.setdefault(site, np.array([pos]))
        available['text'][pos] = True
        content['text'][pos, 0] = 1.
        extra[pos, 0] = 1.
        if site == 'ferrero':
            available['video'][pos] = True
            content['video'][pos, 4] = 1.
            windows = read_csv(OLD_MEDIA / 'ferrero_motion_windows.csv')
            if len(windows) != 3 or windows.window_s.tolist() != [192., 203., 216.]:
                raise ValueError('Cached Ferrero windows changed')
            dynamic[pos] = windows[list(MOTION)].median().to_numpy()
            extra[pos, 1] = 1.
    content['video'] = np.column_stack((content['video'], dynamic))
    controls = np.zeros((len(index), 2))
    for row in read_json(OLD_MEDIA / 'additional_evidence.json'):
        positions = index.get_indexer(row['grid_ids'])
        if (positions < 0).any() or set(poi_index.loc[row['poi_ids'], 'grid_id']) != set(row['grid_ids']):
            raise ValueError('Additional facility identity changed')
        if any(np.intersect1d(ix, positions).size for ix in sites.values()):
            raise ValueError('Overlapping additional facility')
        sites[row['site']] = positions
        content['text'][positions, row['text_index']] = 1 / len(positions)
        content['photos'][positions, 4 + module.CUES.index(row['photo_cue'])] = 1 / len(positions)
        controls[positions] = 1 / len(positions)
        for name in ('text', 'photos'):
            available[name][positions] = True
    coverage = np.column_stack((coverage, extra, controls))
    reference = read_csv(ROOT / 'Media_support_diagnostic_20261121/independent_QA/Independent_grid_availability.csv')
    assert np.array_equal(reference.grid_id.to_numpy(), index.to_numpy())
    for name, width, count in [('text', 4, 14), ('photos', 8, 14), ('video', 11, 11)]:
        if content[name].shape != (1980, width) or int(available[name].sum()) != count:
            raise ValueError(f'Media shape/support changed: {name}')
        np.testing.assert_array_equal(available[name], reference[name].to_numpy(bool))
        if np.any(content[name][~available[name]]) or not np.isfinite(content[name]).all():
            raise ValueError('Content outside support or nonfinite')
    if int(np.logical_or.reduce(list(available.values())).sum()) != 17:
        raise ValueError('Media union must be 17')
    groups = {k: sorted(map(int, v)) for k, v in sites.items()}
    all_positions = [i for group in groups.values() for i in group]
    if len(all_positions) != len(set(all_positions)):
        raise ValueError('Facility groups overlap')
    return coverage, content, available, groups


def exclude_groups(train: np.ndarray, groups: dict[str, list[int]]) -> np.ndarray:
    """Exclude every member whenever a facility candidate group is not wholly eligible."""
    result = train.copy()
    for positions in groups.values():
        if not result[positions].all():
            result[positions] = False
    return result


def scale(values: np.ndarray, support: np.ndarray, train: np.ndarray, clip: float, floor: float = 1e-6) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit each column on eligible supported training cells, retaining constant zero columns."""
    mask = np.broadcast_to(support[:, None], values.shape) if support.ndim == 1 else support
    valid = mask & train[:, None]
    count = valid.sum(0)
    safe = count.clip(min=1)
    mean = np.where(valid, values, 0).sum(0) / safe
    centered = values - mean
    sd = np.sqrt(np.where(valid, centered ** 2, 0).sum(0) / safe)
    transformed = np.where(mask & (count > 0) & (sd > floor), (centered / np.maximum(sd, floor)).clip(-clip, clip), 0).astype('f4')
    if not np.isfinite(transformed).all():
        raise ValueError('Nonfinite scaled feature')
    return transformed, dict(count=count.tolist(), mean=mean.tolist(), sd=sd.tolist(), clip=clip, floor=floor)


def gwr(raw: dict[str, np.ndarray], train: np.ndarray, buffer_m: int, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Source unpooled GWR algebra refitted with the new whole-facility training set."""
    # Labels exist only in train; validation/test values are never referenced.
    # Source GWR standardization remains FP64 with no clipping or FP32 cast.
    values = raw['structure']; mean = values[train].mean(0); sd = values[train].std(0)
    x = np.where(sd > 1e-8, (values - mean) / np.maximum(sd, 1e-8), 0.)
    z = np.column_stack((x, np.ones(len(train))))
    a = z[train]; residual = (raw['target'] - raw['prior'])[train]
    _, _, rank, _ = np.linalg.lstsq(a, residual, rcond=1e-8)
    if rank != 6:
        raise ValueError('Unidentified GWR structural anchor')
    upper = np.triu_indices(6)
    moments = np.column_stack((a[:, upper[0]] * a[:, upper[1]], a * residual[:, None]))
    distances = cdist(raw['xy'], raw['xy'][train])
    separated = distances[train] >= buffer_m
    if not separated.any(1).all():
        raise ValueError('No buffered training reference for some cell')
    kth = min(len(a) - 1, max(1, int(np.ceil(len(a) * fraction)) - 1))
    bandwidth = np.partition(distances, kth, axis=1)[:, kth].clip(1)
    weights = np.exp(-.5 * (distances / bandwidth[:, None]) ** 2)
    predictions = []
    for excluded in (False, True):
        w = weights if not excluded else weights[train] * separated
        w = w / w.sum(1, keepdims=True)
        products = w @ moments
        gram = np.empty((len(w), 6, 6))
        gram[:, upper[0], upper[1]] = products[:, :21]
        gram[:, upper[1], upper[0]] = products[:, :21]
        beta = (np.linalg.pinv(gram, rcond=1e-10, hermitian=True) @ products[:, 21:, None])[:, :, 0]
        predictions.append(np.einsum('ij,ij->i', z[train] if excluded else z, beta))
    return predictions[0], residual - predictions[1]


def make_design(raw: dict[str, np.ndarray], media_cov: np.ndarray, content: dict[str, np.ndarray], available: dict[str, np.ndarray], train: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Refit all scalers from raw fields under one identical train mask for every arm."""
    n = len(train); all_rows = np.ones(n, bool); states = {}; values = {}
    for name, array, support, bound in [('structure', raw['structure'], all_rows, 8.), ('coverage', raw['coverage'], all_rows, 8.), ('optical', raw['optical'], raw['optical_support'], 8.), ('activity', raw['activity'], raw['text_present'], 6.), ('media_coverage', media_cov, all_rows, 6.)]:
        values[name], states[name] = scale(array, support, train, bound)
    values['x0'] = np.column_stack((values.pop('structure'), ((raw['xy'] - raw['xy'][train].mean(0)) / 8000).astype('f4'))).astype('f4')
    values['anchor'] = np.column_stack((values['x0'][:, :5], np.ones(n))).astype('f4')
    values['x1'], values['x2'], values['x3'] = values.pop('coverage'), values.pop('activity'), values.pop('optical')
    for name in MODALITIES:
        values['media_' + name], states['media_' + name] = scale(content[name], available[name], train, 6.)
    return values, states


def prepare() -> dict[str, Any]:
    """Create the portable raw evidence package and all nested mask/scaler checks, no fit."""
    started = perf_counter();raw, poi = raw_inputs()
    cov, content, available, groups = media_inputs(pd.Index(raw['grid_id']), poi)
    prepared = BUNDLE / 'prepared';prepared.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(prepared / 'raw_inputs.npz', **raw, media_coverage=cov, **{'media_' + k: v for k, v in content.items()}, **{'support_' + k: v for k, v in available.items()})
    publish_json(prepared / 'facility_groups.json', groups)
    folds = [];designs = [];counts = []
    for layout, path in BANKS.items():
        SOURCE_FILES.add(path)
        with np.load(path, allow_pickle=False) as old:
            np.testing.assert_array_equal(raw['target'], old['target'])
            np.testing.assert_allclose(raw['prior'], old['prior'], atol=1e-14, rtol=0)
            assert old['manifest'].item() == fingerprint(MANIFEST)
            for prefix, buffer_m, block, inner_n in json.loads(old['plan'].item()):
                outer_train = exclude_groups(old[f'{prefix}_{inner_n}_train'], groups)
                keys = []
                for i in range(inner_n + 1):
                    key = f'{prefix}_{i}'
                    held = old[key + '_valid'].copy() if i == inner_n else old[key + '_valid'] & outer_train
                    train = exclude_groups(old[key + '_train'] & outer_train, groups)
                    if not held.any() or int(train.sum()) < 14 or (train & held).any():
                        raise ValueError('Empty/overlapping new nested fold')
                    if any(train[ix].any() and not train[ix].all() for ix in groups.values()):
                        raise ValueError('Partial facility in train')
                    distance = float(cdist(raw['xy'][train], raw['xy'][held]).min())
                    if distance < buffer_m - 1e-6:
                        raise ValueError('Geographic exclusion buffer violated')
                    values, states = make_design(raw, cov, content, available, train)
                    dest = prepared / layout;dest.mkdir(exist_ok=True)
                    np.savez_compressed(dest / (key + '.npz'), **values, train=train, held=held, prior=raw['prior'], text_present=raw['text_present'], grid_id=raw['grid_id'])
                    publish_json(dest / (key + '_scalers.json'), states)
                    description = dict(layout=layout, key=key, prefix=prefix, buffer_m=int(buffer_m), block=str(block), stage='outer' if i == inner_n else 'inner', train=int(train.sum()), original_train=int(old[key + '_train'].sum()), held=int(held.sum()), original_held=int(old[key + '_valid'].sum()), excluded_training_cells=int(old[key + '_train'].sum() - train.sum()), min_train_held_m=distance, supported_training={k: int((train & available[k]).sum()) for k in MODALITIES})
                    designs.append(description);keys.append(key)
                folds.append(dict(layout=layout, prefix=prefix, buffer_m=int(buffer_m), block=str(block), inner_keys=keys[:-1], outer_key=keys[-1]))
    if len(folds) != 34 or len(designs) != 225:
        raise ValueError('Expected original34 outer/191 inner spatial region designs')
    publish_json(prepared / 'folds.json', folds)
    pd.DataFrame(designs).to_csv(prepared / 'design_counts.csv', index=False)
    publish_json(prepared / 'raw_schema.json', {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in raw.items()})
    SOURCE_FILES.update([ROOT / 'Analysis/run_grid_image_text_pilot.py', ROOT / 'Analysis/run_qiantang_gpu_residual.py', ROOT / 'Analysis/benchmark_block_stability.py', ROOT / 'Analysis/benchmark_content_controls.py', ROOT / 'Analysis/benchmark_mm_social_ablation.py', ROOT / 'Analysis/benchmark_mm_strict_media.py', ROOT / 'Analysis/benchmark_mm_media_extended.py', ROOT / 'Analysis/run_mm_paired_fusion.py', ROOT / 'plan/task-packets/video_joint_implementation_20261121.md', BUNDLE / 'source_snapshot/media_primitives.py', BUNDLE / 'source_snapshot/c_source_core.py'])
    pins = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): fingerprint(p) for p in sorted(SOURCE_FILES)}
    publish_json(BUNDLE / 'SOURCE_MANIFEST.json', dict(source_sha256=pins, raw_field_origin='actual manifest/predictors/rawS2/POI/cached facility evidence; no inverse-clipping', media_union=17, video_support=11, source_root=str(ROOT)))
    result = dict(status='CPU_RAW_MASK_SCALER_PREPARATION_PASS_GWR_BANK_PENDING', grids=1980, outer_folds=34, inner_designs=191, masks_and_scalers=225, media_support={k: int(v.sum()) for k, v in available.items()}, media_union=17, facility_groups=len(groups), media_covariate_columns=cov.shape[1], excluded_training_cells_range=[min(d['excluded_training_cells'] for d in designs), max(d['excluded_training_cells'] for d in designs)], inner_validation_coverage_changes=sum(d['held'] != d['original_held'] for d in designs if d['stage'] == 'inner'), seconds=perf_counter() - started, Torch_imported='torch' in sys.modules, neural_forward_calls=0, CUDA_initialized=False, original_sources_modified=False)
    if result['Torch_imported']:
        raise RuntimeError('CPU preparation imported Torch')
    publish_json(BUNDLE / 'CPU_DATA_CHECKS.json', result)
    return result


def fixture() -> dict[str, Any]:
    """Refit one actual facility-exclusive GWR fold; keep full-bank qualification closed."""
    prepared = BUNDLE / 'prepared';folds = read_json(prepared / 'folds.json')
    audit = pd.read_csv(prepared / 'design_counts.csv')
    outer = audit[audit.stage.eq('outer')].sort_values('excluded_training_cells', ascending=False, kind='stable').iloc[0]
    fold = next(f for f in folds if f['layout'] == outer.layout and f['outer_key'] == outer.key)
    raw = dict(np.load(prepared / 'raw_inputs.npz', allow_pickle=False));design = dict(np.load(prepared / fold['layout'] / (fold['outer_key'] + '.npz'), allow_pickle=False))
    train = design['train'];started = perf_counter()
    base, residual = gwr(raw, train, fold['buffer_m'], .25)
    elapsed = perf_counter() - started
    # Changing every held/buffer response cannot alter a train-only GWR query.
    sentinel = dict(raw);sentinel['target'] = raw['target'].copy();sentinel['target'][~train] = 123456789.
    other_base, other_residual = gwr(sentinel, train, fold['buffer_m'], .25)
    np.testing.assert_array_equal(base, other_base);np.testing.assert_array_equal(residual, other_residual)
    if not np.isfinite(base).all() or not np.isfinite(residual).all():
        raise ValueError('GWR fixture nonfinite')
    np.savez_compressed(prepared / 'single_fold_gwr_fixture.npz', base=base, residual_train=residual.astype('f4'), train=train, held=design['held'], bandwidth_fraction=np.array(.25))
    result = dict(status='SINGLE_REAL_FOLD_GWR_REBUILD_PASS_FULL_BANK_PENDING', fold=fold, train=int(train.sum()), held=int(design['held'].sum()), fixed_fixture_fraction=.25, fraction_not_selected_from_outer_outcomes=True, held_target_sentinel_invariance=True, CPU_single_GWR_seconds=elapsed, estimated_full_GWR_calls=191 * 4 + 34, estimated_full_GWR_seconds=elapsed * (191 * 4 + 34), estimate_is_not_measurement=True, finite_residuals=True, no_neural_forward=True, Torch_imported='torch' in sys.modules, full_GPU_qualification_ready=False)
    publish_json(BUNDLE / 'CPU_SINGLE_FOLD_RECEIPT.json', result)
    return result


def build_gwr_bank() -> dict[str, Any]:
    """Select GWR bandwidth on new inner masks; rebuild all residuals before any neural run."""
    started = perf_counter();protocol = read_json(BUNDLE / 'PRE_RUN_PROTOCOL.json')
    deadline = started + protocol['GWR']['CPU_build_max_wall_seconds']
    prepared = BUNDLE / 'prepared';raw = dict(np.load(prepared / 'raw_inputs.npz', allow_pickle=False));folds = read_json(prepared / 'folds.json');records = []
    for fold in folds:
        scores = {bw: [] for bw in BANDWIDTHS};inner_cache = {}
        for key in fold['inner_keys']:
            values = dict(np.load(prepared / fold['layout'] / (key + '.npz'), allow_pickle=False))
            for bw in BANDWIDTHS:
                if perf_counter() >= deadline:
                    raise TimeoutError('Registered CPU GWR-bank budget reached; retain partial files, no GPU admission')
                base, residual = gwr(raw, values['train'], fold['buffer_m'], bw)
                score = np.maximum(raw['prior'] + base, 0);share = score * (100 / score.sum())
                scores[bw].append(float(np.abs(share[values['held']] - raw['target'][values['held']]).mean()))
                inner_cache[key, bw] = base, residual
        selected = min(BANDWIDTHS, key=lambda bw: (float(np.mean(scores[bw])), BANDWIDTHS.index(bw)))
        for key in [*fold['inner_keys'], fold['outer_key']]:
            if perf_counter() >= deadline:
                raise TimeoutError('Registered CPU GWR-bank budget reached before publishing a complete bank')
            path = prepared / fold['layout'] / (key + '.npz');values = dict(np.load(path, allow_pickle=False))
            base, residual = inner_cache[key, selected] if key in fold['inner_keys'] else gwr(raw, values['train'], fold['buffer_m'], selected)
            values['base'] = base;values['residual_train'] = residual.astype('f4');values['target_train'] = raw['target'][values['train']]
            values['target_held'] = raw['target'][values['held']]  # Never passed to model/loss; read only after durable candidates.
            np.savez_compressed(path, **values)
        records.append({**fold, 'bandwidth_fraction': selected, 'inner_region_equal_MAE': {str(k): float(np.mean(v)) for k, v in scores.items()}})
        publish_json(BUNDLE / 'GWR_BUILD_PROGRESS.json', dict(completed=len(records), total=34, elapsed_seconds=perf_counter() - started))
        print(json.dumps(dict(fold=fold['prefix'], layout=fold['layout'], complete=len(records)), ensure_ascii=False), flush=True)
    publish_json(prepared / 'GWR_SELECTION.json', records)
    pins = {p.relative_to(BUNDLE).as_posix(): fingerprint(p) for p in sorted(prepared.rglob('*')) if p.is_file()}
    if perf_counter() >= deadline:
        raise TimeoutError('CPU GWR budget reached during final data fingerprint/publication; no completion admission')
    publish_json(BUNDLE / 'DATA_PACKAGE_MANIFEST.json', dict(status='ALL225_RAW_REFITTED_FACILITY_EXCLUSIVE_BANKS_COMPLETE', files_sha256=pins, folds=34, inner_designs=191, GWR_calls=798, CPU_seconds_scope='wall measured below, host CPU not metered by this function', wall_seconds=perf_counter() - started, target_unchanged=True, outer_held_unchanged=True, CUDA_initialized=False, Torch_imported='torch' in sys.modules))
    return dict(status='ALL225_RAW_REFITTED_FACILITY_EXCLUSIVE_BANKS_COMPLETE', seconds=perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('phase', choices=['prepare', 'fixture', 'build-gwr']);args = parser.parse_args()
    if os.name == 'nt' and BUNDLE.resolve().drive.upper() != 'E:':
        raise RuntimeError('Task outputs must physically reside on E')
    with threadpool_limits(limits=2):
        result = {'prepare': prepare, 'fixture': fixture, 'build-gwr': build_gwr_bank}[args.phase]()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
