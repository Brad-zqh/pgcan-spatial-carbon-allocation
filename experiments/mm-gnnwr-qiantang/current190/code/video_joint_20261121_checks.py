"""CPU schema/math/source checks and portable package freeze; no neural imports or fitting."""
from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

from video_joint_20261121_data import BUNDLE, ROOT, BANKS, MODALITIES, SPECTRAL, PREDICTORS, fingerprint, read_json, publish_json, scale
import numpy as np
import pandas as pd


def verify() -> dict[str, Any]:
    """Check every real fold, protected input hash, facility group and held grid identity."""
    started = perf_counter();prepared = BUNDLE / 'prepared';raw = dict(np.load(prepared / 'raw_inputs.npz', allow_pickle=False));groups = read_json(prepared / 'facility_groups.json');folds = read_json(prepared / 'folds.json')
    manifest = read_json(BUNDLE / 'DATA_PACKAGE_MANIFEST.json')
    if manifest['status'] != 'ALL225_RAW_REFITTED_FACILITY_EXCLUSIVE_BANKS_COMPLETE':
        raise RuntimeError('Incomplete CPU GWR preparation')
    for file, digest in manifest['files_sha256'].items():
        if fingerprint(BUNDLE / file) != digest:
            raise ValueError('Prepared bank changed: ' + file)
    source = read_json(BUNDLE / 'SOURCE_MANIFEST.json')
    for name, digest in source['source_sha256'].items():
        p = Path(name);p = p if p.is_absolute() else ROOT / p
        if fingerprint(p) != digest:
            raise ValueError('Original source changed during preparation: ' + name)
    old_receipt = ROOT / 'Multimodal_pilot/activity_residual_20261114/paired_fusion_20261118/inputs.json'
    archive = read_json(old_receipt)
    extra_sources = [old_receipt, old_receipt.parent / 'new_evidence_provenance.json']
    for name, expected in archive['sha256'].items():
        p = Path(name)
        if fingerprint(p) != expected:
            raise ValueError('Archived media provenance input changed: ' + p.name)
        extra_sources.append(p)
    for p in extra_sources:
        source['source_sha256'][p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)] = fingerprint(p)
    publish_json(BUNDLE / 'SOURCE_MANIFEST.json', source)
    seen = 0;partitions: dict[tuple[str, int], list[np.ndarray]] = {};candidates = []
    for fold in folds:
        with np.load(BANKS[fold['layout']], allow_pickle=False) as old:
            for key in [*fold['inner_keys'], fold['outer_key']]:
                z = dict(np.load(prepared / fold['layout'] / (key + '.npz'), allow_pickle=False));train = z['train'];held = z['held']
                if (train & held).any() or not np.array_equal(z['grid_id'], raw['grid_id']):
                    raise ValueError('Split/grid identity changed')
                if not np.array_equal(z['target_train'], raw['target'][train]) or not np.array_equal(z['target_held'], raw['target'][held]):
                    raise ValueError('Target values changed')
                if any(train[ix].any() and not train[ix].all() for ix in groups.values()):
                    raise ValueError('Partial facility in any neural/control training set')
                for name, width in [('x0', 7), ('x1', 6), ('x2', 18), ('x3', 32), ('anchor', 6), ('media_coverage', 14), ('media_text', 4), ('media_photos', 8), ('media_video', 11)]:
                    if z[name].shape != (1980, width) or z[name].dtype != np.float32 or not np.isfinite(z[name]).all():
                        raise ValueError('Wrong finite FP32 interface: ' + name)
                for name in MODALITIES:
                    if np.any(z['media_' + name][~raw['support_' + name]]):
                        raise ValueError('Unsupported direct media design nonzero')
                for column in ('base', 'prior'):
                    if z[column].dtype != np.float64 or not np.isfinite(z[column]).all():
                        raise ValueError('Invalid FP64 baseline')
                if z['residual_train'].shape != (int(train.sum()),) or z['residual_train'].dtype != np.float32:
                    raise ValueError('RMS residual has wrong source dtype/shape')
                if key == fold['outer_key']:
                    np.testing.assert_array_equal(held, old[key + '_valid'])
                    partitions.setdefault((fold['layout'], fold['buffer_m']), []).append(held)
                # Non-T covariates do not fit the train scaler: only query values change.
                changed = raw['activity'].copy();changed[~train] = 999999.
                _, a = scale(raw['activity'], raw['text_present'], train, 6.)
                _, b = scale(changed, raw['text_present'], train, 6.)
                if a != b:
                    raise ValueError('Outside-train features altered fitted scaling')
                video_n = int((train & raw['support_video']).sum())
                if video_n >= 2 and np.any(z['media_video'][train]):
                    candidates.append(dict(layout=fold['layout'], key=key, train_n=int(train.sum()), video_train_n=video_n))
                seen += 1
    if seen != 225 or len(partitions) != 6:
        raise ValueError('Incomplete spatial design')
    for masks in partitions.values():
        if not np.all(np.stack(masks).sum(0) == 1):
            raise ValueError('Outer held cells do not partition all1980 grids')
    raw_source = (ROOT / 'Analysis/pack_mm_gnnwr_activity.py').read_text(encoding='utf-8-sig')
    terms = ast.literal_eval(next(n.value for n in ast.parse(raw_source).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'ACTIVITY' for t in n.targets)))
    structural = ['z_log1p_' + k for k in PREDICTORS] + ['z_prior_share_pp']
    enterprise = ['z_log1p_count_' + k for k in terms] + ['z_count_fraction_' + k for k in terms]
    optical = [date + '__' + name for date in ('2025-03-20','2025-06-28','2025-08-20','2025-12-18') for name in SPECTRAL]
    places = pd.read_csv(ROOT / 'Multimodal_pilot/media_geolocation/media_locations.csv', keep_default_na=False)
    eligible = places[places.published_at.str.startswith('2025') & places.kind.isin(['photo','video']) & places.site_ids.ne('') & ~places.site_ids.str.contains('|', regex=False) & places.facility_anchor_grids.ne('')]
    cov_names = ['log_platform_count_' + k for k in sorted(eligible.platform.unique())] + ['archived_' + k + '_availability' for k in MODALITIES] + ['reviewed_' + k + '_availability' for k in MODALITIES] + ['new_public_text_availability','new_public_video_availability','added_paired_text_availability','added_paired_photo_availability']
    original_text = pd.read_csv(ROOT / 'Multimodal_pilot/social_media_fusion_20261113/grid_social_features.csv', nrows=0).columns
    visual = pd.read_csv(ROOT / 'Multimodal_pilot/spatial_model_benchmark_20261114/photo_video_features.csv', nrows=0).columns
    onsite_text = [k for k in original_text if k.startswith('text_')]
    onsite_photo = [k for k in visual if k.startswith('photo_')] + ['photo_reviewed_' + k for k in ('production','cargo','exhibit','frontage')]
    onsite_video = [k for k in visual if k.startswith('video_')] + ['video_reviewed_' + k for k in ('production','cargo','exhibit','frontage')] + ['local_motion_median','local_motion_p90','fraction_above_1px']
    feature_groups = [('structure_coordinate',structural + ['T_centered_easting_div8000','T_centered_northing_div8000']),('source_coverage',['POI_present','log1p_POI_count'] + ['S2_available_' + d for d in ('2025-03-20','2025-06-28','2025-08-20','2025-12-18')]),('optical',optical),('enterprise',enterprise),('enterprise_structure_interaction',[a + '__x__' + b for a in enterprise for b in structural]),('media_availability',cov_names),('facility_text',onsite_text),('photographs',onsite_photo),('video',onsite_video)]
    dictionary = [dict(column=i,group=group,feature=name,units='train-scaled descriptor; see saved scaler; coordinates use8000m',support='explicit modality mask for content') for i,(group,name) in enumerate((g,n) for g,names in feature_groups for n in names)]
    if len(dictionary) != 190 or [len(onsite_text),len(onsite_photo),len(onsite_video),len(cov_names)] != [4,8,11,14]:
        raise ValueError('Actual feature dictionary does not match graph/control190-column interface')
    pd.DataFrame(dictionary).to_csv(BUNDLE / 'FEATURE_DICTIONARY.csv', index=False)
    # CPU-only algebra checks of the allocation/mask operation, never a neural forward.
    value = np.array([-.1, .2, .4]);positive = np.maximum(value, 0);share = positive * (100 / positive.sum())
    np.testing.assert_allclose(share.sum(), 100., atol=1e-12, rtol=0)
    empty, _ = scale(np.arange(12.).reshape(4, 3), np.zeros(4, bool), np.ones(4, bool), 6.)
    constant, _ = scale(np.ones((4, 3)), np.ones(4, bool), np.ones(4, bool), 6.)
    assert not empty.any() and not constant.any()
    qualification = sorted(candidates, key=lambda x: (-x['train_n'], -x['video_train_n'], x['layout'], x['key']))[0]
    qualification.update(scope='ENGINEERING_SMOKE_ONLY', scientific_admission=False, full_budget_or_rank_verified=False, selection='Largest eligible training workload with nonconstant supported video; no outcome scores used', fixed_paths=[dict(arm=a, objective='share', rho=.1) for a in ('full','no_video')], fixed_steps=4, initial_updates=12, fresh_resume_updates=2, total_updates=14, batch2_vs_serial1_tolerances=dict(atol=1e-5, rtol=1e-4), fresh_resume_state_tolerances=dict(atol=1e-7, rtol=1e-6), actual_gradient_routing_verified=False, separate_same_workload_batch_profile_updates=512)
    publish_json(BUNDLE / 'QUALIFICATION_PLAN.json', qualification)
    code_dir = BUNDLE / 'code';code_dir.mkdir(exist_ok=True)
    for p in sorted((ROOT / 'Analysis').glob('video_joint_20261121_*.py')):
        ast.parse(p.read_text(encoding='utf-8-sig'))
        shutil.copyfile(p, code_dir / p.name)
    dependency_versions = {name: importlib.metadata.version(name) for name in ('numpy', 'pandas', 'scipy', 'pyproj', 'scikit-learn', 'threadpoolctl')}
    resources = dict(os=platform.platform(), CPU_logical=os.cpu_count(), task_CPU_threads=2, disk_free_GiB=shutil.disk_usage(BUNDLE).free / 2 ** 30, GPU_probed=False, CUDA_initialized=False, A800_currently_available=False, A800_state_source='root explicit2026-11-21 steering; released2026-11-18 tasks; new formal image/task not yet admitted')
    publish_json(BUNDLE / 'CPU_ENVIRONMENT.json', dict(dependencies=dependency_versions, resources=resources, generated_file_storage=str(BUNDLE.resolve())))
    result = dict(status='ALL225_SOURCE_RAW_MASK_SCALER_GWR_CPU_CHECKS_PASS_GPU_UNQUALIFIED', designs=225, original_held_partitions=6, held_cells_per_setting=1980, train_facility_groups_whole=True, every_model_same_new_train=True, source_pins_unchanged=True, nontrain_feature_scaler_invariance=True, zero_support_and_constant_content_exact_zero=True, actual_video_input_tensor_gradient_test='NOT_RUN_REQUIRES_CUDA_ROOT_GATE', neural_forward_calls=0, neural_backward_calls=0, optimizer_updates=0, Torch_imported='torch' in sys.modules, CUDA_initialized=False, seconds=perf_counter() - started)
    if result['Torch_imported']:
        raise RuntimeError('CPU check imported Torch')
    publish_json(BUNDLE / 'CPU_FINAL_CHECKS.json', result)
    protocol = read_json(BUNDLE / 'PRE_RUN_PROTOCOL.json')
    protocol['GWR']['measured_full_build_wall_seconds'] = manifest['wall_seconds']
    protocol['GPU_qualification'] = qualification
    protocol.pop('baseline_positive_configuration_counts', None)
    protocol['baseline_unique_positive_estimator_fit_configs_per_inner'] = dict(Ridge=4, HistGradientBoosting=6, RandomForest=6, ExtraTrees=6)
    baseline_path = ROOT / 'Analysis/video_joint_20261121_baselines.py'
    baseline_spec = importlib.util.spec_from_file_location('video_joint_cpu_candidate_contract', baseline_path)
    assert baseline_spec and baseline_spec.loader
    baseline_module = importlib.util.module_from_spec(baseline_spec);baseline_spec.loader.exec_module(baseline_module)
    explicit = {family: baseline_module.configurations(family) for family in ('Ridge','HistGradientBoosting','RandomForest','ExtraTrees')}
    assert all(len(options) == 13 and options[0]['strength'] == 0 and len(options[1:]) == 12 for options in explicit.values())
    protocol['baseline_explicit_prediction_candidate_lists'] = explicit
    protocol['baseline_prediction_candidate_counts_per_method'] = dict(zero=1, positive=12, total=13)
    protocol['baseline_budget_interpretation'] = 'Ridge4 and each tree6 unique positive fitted estimators per inner design; strengths reuse those fits to form12 positive prediction candidates pluszero=13. Equal prediction-candidate count does not mean equal fitted-estimator count,optimizer updates or CPU/GPU time. Same newtrain/held/input and train-selection separation are the matched comparison boundary; costs are reported separately.'
    protocol['stage_coverage'] = 'This VJ phase has4 strong same-information controls and8 neural content/architecture arms. Existing GNNWR-family D/E experiments remain a separate stage; no claim of covering all algorithms or all possible optima.'
    protocol['baseline_max_actual_fits'] = 191 * 22 + 34 * 8
    protocol['finite_planning_budget_not_launch_permission'] = dict(neural_max_path_updates=4572480, neural_proposed_max_wall_seconds=28800, neural_proposed_max_host_CPU_seconds=30000, baseline_max_fits=4474, baseline_proposed_max_wall_seconds=7200, GPU_scientific_wall_budget_requires_actual_qualification_first=True)
    publish_json(BUNDLE / 'PRE_RUN_PROTOCOL.json', protocol)
    portable_files = [p for p in sorted(BUNDLE.rglob('*')) if p.is_file() and not any(s in p.parts for s in ('runtime_cache', 'runs')) and p.name not in ('REGISTRATION.json', 'CLOSED_GATES_CHECKS.json', 'DELIVERY.json') and not p.name.endswith('.pending') and not p.name.startswith('GATE_')]
    registration = dict(version='MM-GNNWR-VJ1', status='CPU_VALIDATED_GPU_UNQUALIFIED_NEW_PROTOCOL', portable_files_sha256={p.relative_to(BUNDLE).as_posix(): fingerprint(p) for p in portable_files}, graph='source C spatial b/i/t plus jointly trained availability14+facilitytext4+photo8+video11 coefficients, common forward/shared loss', parameter_count_per_path=2104, full_information_columns=190, data_package_manifest_sha256=fingerprint(BUNDLE / 'DATA_PACKAGE_MANIFEST.json'), protocol_sha256=fingerprint(BUNDLE / 'PRE_RUN_PROTOCOL.json'), raw_source_manifest_sha256=fingerprint(BUNDLE / 'SOURCE_MANIFEST.json'), CUDA_qualified=False, scientific_results=False, original_C_results_same_protocol_comparable=False)
    publish_json(BUNDLE / 'REGISTRATION.json', registration)
    for stage in ('qualification', 'resume-qualification', 'profile', 'science', 'baselines'):
        gate = dict(controller='root', authorized=False, stage=stage, reason='No actual resource-backed root gate or current available A800 task; template only', registration_sha256=fingerprint(BUNDLE / 'REGISTRATION.json'), data_package_manifest_sha256=fingerprint(BUNDLE / 'DATA_PACKAGE_MANIFEST.json'), not_before_unix=0, expires_unix=0, max_wall_seconds=0, max_CPU_seconds=0, max_trajectory_updates=0, execution_kind=None, GPU_uuid=None, allocator_fraction=0, torch_version=None, cuda_runtime_version=None, output_directory=str(BUNDLE / 'runs' / stage), no_automatic_retry=True)
        publish_json(BUNDLE / ('GATE_' + stage + '_CLOSED.json'), gate)
    rejected = []
    for stage in ('qualification', 'resume-qualification', 'profile', 'science'):
        gate = BUNDLE / ('GATE_' + stage + '_CLOSED.json')
        command = [sys.executable, '-B', '-X', 'utf8', str(code_dir / 'video_joint_20261121_runner.py'), stage, '--bundle', str(BUNDLE), '--gate', str(gate), '--gate-sha256', fingerprint(gate)]
        child = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
        if child.returncode == 0 or 'Root resource-backed gate is closed' not in child.stderr:
            raise RuntimeError('Closed neural gate did not reject before model/runtime work')
        rejected.append(stage)
    gate = BUNDLE / 'GATE_baselines_CLOSED.json'
    command = [sys.executable, '-B', '-X', 'utf8', str(code_dir / 'video_joint_20261121_baselines.py'), '--bundle', str(BUNDLE), '--gate', str(gate), '--gate-sha256', fingerprint(gate)]
    child = subprocess.run(command, capture_output=True, text=True, encoding='utf-8')
    if child.returncode == 0 or 'Baseline scientific fitting is not authorized' not in child.stderr:
        raise RuntimeError('Closed baseline gate did not reject')
    # A CPU in-memory gate-schema fixture does not create a real permission file.
    runner_spec = importlib.util.spec_from_file_location('video_joint_cpu_gate_fixture', code_dir / 'video_joint_20261121_runner.py')
    assert runner_spec and runner_spec.loader
    runner = importlib.util.module_from_spec(runner_spec);runner_spec.loader.exec_module(runner)
    mock = dict(controller='root',authorized=True,stage='qualification',not_before_unix=99,expires_unix=101,registration_sha256='pinned',data_package_manifest_sha256='pinned',execution_kind='root_approved_local_gpu',GPU_uuid='CPU_MOCK_ONLY',allocator_fraction=.01,torch_version='CPU_MOCK_ONLY',cuda_runtime_version='CPU_MOCK_ONLY',resource_owner_policy_path='fake_policy',resource_owner_policy_sha256='pinned',resource_observation_path='fake_observation',resource_observation_sha256='pinned',max_wall_seconds=1,max_CPU_seconds=1,max_trajectory_updates=12)
    runner.time = lambda: 100
    runner.sha = lambda p: 'pinned'
    runner.read = lambda p: mock if Path(p).name == 'fake_gate' else dict(status='CPU_VALIDATED_GPU_UNQUALIFIED_NEW_PROTOCOL',portable_files_sha256={})
    assert runner.gate_check(Path('fake_bundle'),Path('fake_gate'),'pinned','qualification') == mock
    negatives = []
    for name, value in [('authorized',False),('expires_unix',100),('registration_sha256','wrong'),('resource_owner_policy_sha256','wrong'),('torch_version',''),('stage','science')]:
        previous = mock[name];mock[name] = value
        try:
            runner.gate_check(Path('fake_bundle'),Path('fake_gate'),'pinned','qualification')
        except PermissionError:
            negatives.append(name)
        else:
            raise RuntimeError('CPU mocked gate failed to reject ' + name)
        finally:
            mock[name] = previous
    publish_json(BUNDLE / 'CLOSED_GATES_CHECKS.json', dict(status='ALL5_ACTUAL_CLI_CLOSED_GATES_REJECTED', stages=[*rejected, 'baselines'], rejection_before_third_party_neural_import=True, CPU_in_memory_schema_positive_only=True, CPU_in_memory_negative_fields=negatives, actual_positive_permission_files_created=0, no_neural_forward=True, no_training=True, no_CUDA_context=True, no_GPU_or_baseline_fit_launched=True))
    return result


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
