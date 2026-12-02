"""Root-gated CUDA qualification/science entry; no neural CPU fallback or implicit retry."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time, time
from typing import Any


def sha(path: Path) -> str:
    """Stream a source/data/checkpoint fingerprint."""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path: Path, value: Any) -> None:
    """Write durable JSON without depending on a CUDA synchronization succeeding."""
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def gate_check(bundle: Path, path: Path, digest: str, stage: str) -> dict[str, Any]:
    """Reject before NumPy/Torch/model imports unless an exact root gate is present."""
    if sha(path) != digest:
        raise PermissionError('Gate SHA mismatch')
    gate = read(path)
    if gate.get('authorized') is not True or gate.get('controller') != 'root' or gate.get('stage') != stage:
        raise PermissionError('Root resource-backed gate is closed or belongs to another stage')
    if not gate.get('not_before_unix', float('inf')) <= time() < gate.get('expires_unix', 0):
        raise PermissionError('Root resource gate is outside its fixed validity window')
    for filename, key in [('REGISTRATION.json', 'registration_sha256'), ('DATA_PACKAGE_MANIFEST.json', 'data_package_manifest_sha256')]:
        if sha(bundle / filename) != gate.get(key):
            raise PermissionError('Root gate is not tied to this exact package')
    registration = read(bundle / 'REGISTRATION.json')
    if registration['status'] != 'CPU_VALIDATED_GPU_UNQUALIFIED_NEW_PROTOCOL':
        raise PermissionError('Package is not ready for root review')
    for name, expected in registration['portable_files_sha256'].items():
        if sha(bundle / name) != expected:
            raise PermissionError('Portable code/input fingerprint changed: ' + name)
    if stage in ('profile', 'science') and not gate.get('qualified_receipt_sha256'):
        raise PermissionError('Science requires independently accepted actual qualification receipt')
    if stage in ('profile', 'science'):
        receipt = Path(gate['qualified_receipt_path'])
        if sha(receipt) != gate['qualified_receipt_sha256'] or read(receipt)['status'] != 'ACTUAL_CUDA_VIDEO_JOINT_SMOKE_PASS':
            raise PermissionError('Actual qualification receipt missing or changed')
    if stage == 'science':
        performance = Path(gate['batch32_cost_receipt_path'])
        if sha(performance) != gate.get('batch32_cost_receipt_sha256') or read(performance)['status'] != 'ACTUAL_VJ8_COST_QUALIFICATION_PASS':
            raise PermissionError('Science requires actual same-workload batch/cost qualification')
    if stage == 'resume-qualification':
        receipt = Path(gate['parent_qualification_receipt_path'])
        if sha(receipt) != gate.get('parent_qualification_receipt_sha256') or read(receipt)['status'] != 'CUDA_ROUTING_PARITY_PASS_AWAITING_FRESH_PROCESS_RESUME':
            raise PermissionError('Fresh resume requires the actual initial qualification proof')
        for key in ('resume_checkpoint', 'uninterrupted_checkpoint'):
            if sha(Path(gate[key + '_path'])) != gate.get(key + '_sha256'):
                raise PermissionError('Fresh-resume checkpoint bytes changed')
    if gate.get('execution_kind') == 'aistation_formal_task':
        if not all(gate.get(k) for k in ('platform_task_id', 'image_identity', 'persistent_mounts', 'entry_command', 'environment_identity')):
            raise PermissionError('Formal AIStation task/image/mount/entry/environment not verified')
    elif gate.get('execution_kind') != 'root_approved_local_gpu':
        raise PermissionError('Root has not identified an authorized compute lifecycle')
    if not gate.get('GPU_uuid') or not 0 < gate.get('allocator_fraction', 0) <= 1:
        raise PermissionError('GPU identity/allocation budget missing')
    if not all(gate.get(k) for k in ('torch_version', 'cuda_runtime_version')):
        raise PermissionError('Root must pin the actually verified Torch/CUDA environment')
    for key in ('resource_owner_policy', 'resource_observation'):
        if not gate.get(key + '_path') or sha(Path(gate[key + '_path'])) != gate.get(key + '_sha256'):
            raise PermissionError('Root shared-owner/resource identity proof missing or changed')
    if not all(gate.get(k, 0) > 0 for k in ('max_wall_seconds', 'max_CPU_seconds', 'max_trajectory_updates')):
        raise PermissionError('Positive finite resource ceilings are required')
    return gate


def environment(bundle: Path) -> None:
    """Place every generated cache/temp in the approved bundle before third-party imports."""
    if os.name == 'nt' and bundle.resolve().drive.upper() != 'E:':
        raise RuntimeError('Windows task output/cache must physically reside on E')
    cache = bundle / 'runtime_cache';cache.mkdir(exist_ok=True)
    for name in ('TEMP', 'TMP', 'TMPDIR', 'HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME'):
        os.environ[name] = str(cache)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '2'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def execute(bundle: Path, gate: dict[str, Any], stage: str) -> dict[str, Any]:
    """Run only after a valid gate; publish failure/cost even if CUDA becomes unusable."""
    started, cpu_started = perf_counter(), process_time()
    output = Path(gate['output_directory']).resolve()
    if bundle.resolve() not in output.parents:
        raise PermissionError('Runtime output must be an owned new directory inside the bundle')
    output.mkdir(parents=True, exist_ok=False)  # No silent overwrite, recovery or automatic retry.
    accounting = dict(status='STARTED_NOT_COMPLETE', attempted_trajectory_updates=0, completed_trajectory_updates=0, stage=stage, error=None)
    dump(output / 'entry_identity.json', dict(pid=os.getpid(), started_unix=time(), gate=gate, no_automatic_retry=True))
    torch = None

    def budget(upcoming: int = 0) -> None:
        if time() >= gate['expires_unix'] or perf_counter() - started >= gate['max_wall_seconds'] or process_time() - cpu_started >= gate['max_CPU_seconds']:
            raise TimeoutError('Fixed root process/resource ceiling reached')
        if accounting['attempted_trajectory_updates'] + upcoming > gate['max_trajectory_updates']:
            raise TimeoutError('Fixed root trajectory-update ceiling reached')

    try:
        environment(bundle)
        import numpy as np
        import torch
        from threadpoolctl import threadpool_limits
        model_path = bundle / 'code/video_joint_20261121_model.py'
        model_spec = importlib.util.spec_from_file_location('video_joint_registered_model', model_path)
        if model_spec is None or model_spec.loader is None:
            raise RuntimeError('Registered model snapshot not importable')
        model_code = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_code)
        torch.set_num_threads(2)
        smi = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,driver_version,name', '--format=csv,noheader,nounits'], text=True)
        matches = [s.strip() for s in smi.splitlines() if s.split(',')[0].strip() == gate['GPU_uuid']]
        if len(matches) != 1 or not torch.cuda.is_available():
            raise RuntimeError('Authorized CUDA device is unavailable; CPU fallback forbidden')
        if str(torch.__version__) != gate['torch_version'] or str(torch.version.cuda) != gate['cuda_runtime_version']:
            raise RuntimeError('Environment differs from root-qualified Torch/CUDA identity')
        torch.cuda.set_device(int(gate.get('device_index', 0)))
        torch.cuda.set_per_process_memory_fraction(gate['allocator_fraction'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        device = torch.device('cuda', int(gate.get('device_index', 0)))
        actual_uuid = str(torch.cuda.get_device_properties(device).uuid).lower().removeprefix('gpu-')
        if actual_uuid != gate['GPU_uuid'].lower().removeprefix('gpu-'):
            raise RuntimeError('Visible CUDA device differs from the authorized physical GPU')
        parent = model_code.load_source(bundle)
        prepared = bundle / 'prepared'
        all_folds = read(prepared / 'folds.json')

        def load_view(layout: str, key: str) -> tuple[Any, Any, dict[str, Any]]:
            with np.load(prepared / layout / (key + '.npz'), allow_pickle=False) as bank:
                values = {k: bank[k] for k in bank.files if k != 'target_held'}
            if any(k not in values for k in ('base', 'residual_train', 'target_train')):
                raise RuntimeError('New whole-facility GWR/scaler bank is incomplete')
            view = parent.make_train_view(identity=layout + '/' + key, structure=values['x0'], coverage=values['x1'], text=values['x2'], image=values['x3'], anchors=values['anchor'], text_present=values['text_present'], prior=values['prior'], query_base=values['base'], train_mask=values['train'], target_train=values['target_train'], residual_train=values['residual_train']).moved(device)
            media = np.column_stack((values['media_coverage'], values['media_text'], values['media_photos'], values['media_video'])).astype('f4')
            return view, torch.as_tensor(media, device=device), values

        def save_state(path: Path, graph: Any, optimizer: Any, step: int, specs: list[dict[str, Any]], view: Any, best: Any) -> None:
            budget()
            temporary = path.with_suffix('.pending')
            torch.save(dict(model=graph.state_dict(), optimizer=optimizer.state_dict(), step=step, specs=specs, view_digest=view.digest(), CPU_RNG=torch.get_rng_state(), CUDA_RNG=torch.cuda.get_rng_state(), best_training=best, nu=view.nu.detach(), nu_origin=view.nu_origin, package_manifest_sha256=gate['data_package_manifest_sha256']), temporary)
            temporary.replace(path)
            budget()

        def fit(layout: str, key: str, specs: list[dict[str, Any]], seed: int, maximum: int, destination: Path, checkpoints: tuple[int, ...]) -> tuple[list[Path], Any, Any, Any, Any]:
            destination.mkdir(parents=True, exist_ok=False)
            view, media, values = load_view(layout, key)
            graph = model_code.make_graph(parent, view, specs, seed)
            optimizer = torch.optim.AdamW(graph.parameters(), **parent.OPTIMIZER_SETTINGS, foreach=False, fused=False, capturable=True)
            best_loss = torch.full((len(specs),), float('inf'), device=device, dtype=torch.float64)
            best_state = {k: v.detach().clone() for k, v in graph.state_dict().items()}
            saved = [];device_audited = False;fit_started = perf_counter()
            save_state(destination / 'last.pt', graph, optimizer, 0, specs, view, dict(loss=best_loss, state=best_state))
            save_state(destination / 'step_0.pt', graph, optimizer, 0, specs, view, dict(loss=best_loss, state=best_state))
            for step in range(1, maximum + 1):
                budget(len(specs));optimizer.zero_grad(set_to_none=True)
                losses, parts = graph.loss(view, media)
                losses.sum().backward()
                tensors = [*graph.parameters(), *(p.grad for p in graph.parameters()), view.target_train, view.residual_train, view.nu, media, losses, *parts.values()]
                if any(t is None or t.device != device or not torch.isfinite(t).all() for t in tensors):
                    raise RuntimeError('CUDA parameter/input/output/loss/gradient invariant failed')
                if not device_audited:
                    dump(destination / 'device_audit.json', dict(parameters=str(next(graph.parameters()).device), media_input=str(media.device), forward_outputs={k: str(v.device) for k, v in parts.items()}, loss=str(losses.device), gradients=str(graph.media_weights.grad.device), nu_origin=view.nu_origin, active_video_columns=11, source_parameters_per_path=2067, media_parameters_per_path=37))
                    device_audited = True
                better = losses.detach() < best_loss
                best_loss = torch.minimum(best_loss, losses.detach())
                for name, tensor in graph.state_dict().items():
                    best_state[name][better] = tensor.detach()[better]
                accounting['attempted_trajectory_updates'] += len(specs)
                optimizer.step()
                accounting['completed_trajectory_updates'] += len(specs)
                if step in checkpoints or step % 30 == 0:
                    save_state(destination / 'last.pt', graph, optimizer, step, specs, view, dict(loss=best_loss, state=best_state))
                    dump(output / 'cost_progress.json', {**accounting, 'wall_seconds': perf_counter() - started, 'CPU_seconds': process_time() - cpu_started})
                if step in checkpoints:
                    file = destination / f'step_{step}.pt'
                    save_state(file, graph, optimizer, step, specs, view, dict(loss=best_loss, state=best_state))
                    save_state(destination / 'best_training.pt', graph, optimizer, step, specs, view, dict(loss=best_loss, state=best_state))
                    with torch.no_grad():
                        prediction = graph.predict(view, media)
                        np.savez_compressed(destination / f'predictions_{step}.npz', prediction=prediction.cpu().numpy(), grid_id=values['grid_id'])
                    saved.append(file)
            torch.cuda.synchronize();budget()
            dump(destination / 'fit_receipt.json', dict(status='FIXED_TRAIN_FIT_DURABLE_NOT_HELD_SCORED', paths=len(specs), steps=maximum, trajectory_updates=maximum * len(specs), seconds=perf_counter() - fit_started, path_updates_per_second=maximum * len(specs) / (perf_counter() - fit_started), train_cell_updates_per_second=maximum * len(specs) * len(view.train_index) / (perf_counter() - fit_started), peak_allocated_bytes=torch.cuda.max_memory_allocated(device), peak_reserved_bytes=torch.cuda.max_memory_reserved(device), nu_origin=view.nu_origin, shared_GPU_load=True, new_protocol=True))
            return saved, graph, view, media, optimizer

        if stage == 'qualification':
            definition = read(bundle / 'QUALIFICATION_PLAN.json')
            specs = model_code.qualification_specs()
            _, graph, view, media, optimizer = fit(definition['layout'], definition['key'], specs, SEED := 20261114, 4, output / 'batch2', (3, 4))
            optimizer.zero_grad(set_to_none=True)
            variable_media = media.detach().clone().requires_grad_(True)
            loss, parts = graph.loss(view, variable_media);loss.sum().backward()
            full_rows = [i for i, s in enumerate(specs) if s['arm'] == 'full']
            if not (graph.media_weights.grad[full_rows, -11:].abs().sum() > 0 and variable_media.grad[:, -11:].abs().sum() > 0):
                raise RuntimeError('Actual video tensor/shared-loss gradient route did not pass')
            initial_state = torch.load(output / 'batch2/step_0.pt', map_location=device, weights_only=False)['model']
            if not torch.any(graph.source_flat.detach() != initial_state['source_flat']) or not torch.any(graph.media_weights[full_rows, -11:].detach() != 0):
                raise RuntimeError('Actual common-source/video parameter changes did not pass')
            with torch.no_grad():
                original = graph.predict(view, media)
                removed = media.clone();removed[:, -11:] = 0
                ablated = graph.predict(view, removed)
                if not (original[full_rows] - ablated[full_rows]).abs().max() > 1e-10:
                    raise RuntimeError('Trained full-arm video ablation is numerically inert')
                no_video = [i for i, s in enumerate(specs) if s['arm'] == 'no_video']
                torch.testing.assert_close(original[no_video], ablated[no_video], atol=0, rtol=0)
                support = media[:, -11:].abs().sum(1) > 0
                if torch.any(parts['video'][:, ~support] != 0):
                    raise RuntimeError('Unsupported video content produced a direct local term')
                torch.testing.assert_close(original.sum(1), original.new_full((len(specs),), 100.), atol=1e-10, rtol=0)
            # Same seeded path and same update boundary; tolerances frozen before any GPU result.
            _, serial, _, _, _ = fit(definition['layout'], definition['key'], specs[:1], SEED, 4, output / 'serial1', (4,))
            torch.testing.assert_close(graph.source_flat[:1], serial.source_flat, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(graph.media_weights[:1], serial.media_weights, atol=1e-5, rtol=1e-4)
            budget();accounting['status'] = 'CUDA_ROUTING_PARITY_PASS_AWAITING_FRESH_PROCESS_RESUME'
            accounting.update(scope='ENGINEERING_SMOKE_ONLY', scientific_admission=False, full_budget_or_rank_verified=False, source_and_video_parameters_changed=True, video_input_gradient_nonzero=True, video_parameter_gradient_nonzero=True, video_ablation_effect_nonzero=True, no_video_arm_exact_invariance=True, unsupported_video_direct_term_zero=True, normalization_pass=True, batch2_vs_serial1_four_update_parameter_parity=True, fresh_process_resume_qualified=False, qualification_scope='12 actual path updates; separate fresh-process2-path one-step resume required for completed smoke proof; not full performance/science qualification', resume_checkpoint_sha256=sha(output / 'batch2/step_3.pt'), uninterrupted_checkpoint_sha256=sha(output / 'batch2/step_4.pt'))
        elif stage == 'resume-qualification':
            definition = read(bundle / 'QUALIFICATION_PLAN.json');specs = model_code.qualification_specs()
            view, media, _ = load_view(definition['layout'], definition['key'])
            graph = model_code.make_graph(parent, view, specs, 20261114)
            optimizer = torch.optim.AdamW(graph.parameters(), **parent.OPTIMIZER_SETTINGS, foreach=False, fused=False, capturable=True)
            # Exact root-pinned own checkpoints only; never load an arbitrary external pickle.
            checkpoint = torch.load(gate['resume_checkpoint_path'], map_location=device, weights_only=False)
            reference = torch.load(gate['uninterrupted_checkpoint_path'], map_location=device, weights_only=False)
            if checkpoint['view_digest'] != view.digest() or checkpoint['step'] != 3 or reference['step'] != 4:
                raise RuntimeError('Fresh-resume view or boundary mismatch')
            graph.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
            torch.set_rng_state(checkpoint['CPU_RNG'].cpu());torch.cuda.set_rng_state(checkpoint['CUDA_RNG'].cpu())
            budget(len(specs));optimizer.zero_grad(set_to_none=True)
            losses, _ = graph.loss(view, media);losses.sum().backward()
            if any(p.grad is None or p.grad.device != device or not torch.isfinite(p.grad).all() for p in graph.parameters()):
                raise RuntimeError('Fresh-resume CUDA gradient invariant failed')
            accounting['attempted_trajectory_updates'] += len(specs);optimizer.step();accounting['completed_trajectory_updates'] += len(specs)
            for name, value in graph.state_dict().items():
                torch.testing.assert_close(value, reference['model'][name], atol=1e-7, rtol=1e-6)
            state = optimizer.state_dict()['state'];expected = reference['optimizer']['state']
            for number, values in state.items():
                for name, value in values.items():
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(value, expected[number][name], atol=1e-7, rtol=1e-6)
                    elif value != expected[number][name]:
                        raise RuntimeError('Fresh-resume optimizer counter mismatch')
            save_state(output / 'resumed_last.pt', graph, optimizer, 4, specs, view, checkpoint['best_training'])
            budget();accounting.update(status='ACTUAL_CUDA_VIDEO_JOINT_SMOKE_PASS', scope='ENGINEERING_SMOKE_ONLY', scientific_admission=False, full_budget_or_rank_verified=False, actual_initial_receipt_sha256=gate['parent_qualification_receipt_sha256'], fresh_process_resume_qualified=True, resume_path_updates=2, four_step_parameter_optimizer_parity=True, qualification_combined_updates=14, complete_routing_proof_in_parent_receipt=True)
        elif stage == 'profile':
            definition = read(bundle / 'QUALIFICATION_PLAN.json');specs = model_code.trajectories();reference = None;profiles = []
            for batch in (1, 2, 4, 8):
                batch_started = perf_counter();states = []
                torch.cuda.reset_peak_memory_stats(device)
                for begin in range(0, 8, batch):
                    _, graph, _, _, _ = fit(definition['layout'], definition['key'], specs[begin:begin + batch], 20261114, 4, output / f'batch{batch}' / f'chunk{begin}', (4,))
                    states.append({k: v.detach().clone() for k, v in graph.state_dict().items()})
                combined = {k: torch.cat([s[k] for s in states]) for k in states[0]}
                if reference is None:
                    reference = combined
                else:
                    for name in combined:
                        torch.testing.assert_close(combined[name], reference[name], atol=1e-5, rtol=1e-4)
                elapsed = perf_counter() - batch_started
                utilization = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,utilization.gpu,memory.used', '--format=csv,noheader,nounits'], text=True)
                profiles.append(dict(batch=batch, same_workload_paths=8, steps_per_path=4, path_updates=32, end_to_end_seconds=elapsed, path_updates_per_second=32 / elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(device), peak_reserved_bytes=torch.cuda.max_memory_reserved(device), observed_GPU_snapshot=utilization, timing_scope='same8 independent paths/4 updates incl perchunk loading,initialization,checkpoint and query I/O; shared GPU'))
                dump(output / 'profiles.json', profiles)
            budget();accounting.update(status='ACTUAL_VJ8_COST_QUALIFICATION_PASS', same_workload_profiles=profiles, total_path_updates=128, actual_batch_state_parity=True)
        else:
            specs = model_code.trajectories();outer_states = 0
            for fold in all_folds:
                fold_dir = output / fold['layout'] / fold['prefix'];fold_dir.mkdir(parents=True)
                for key in fold['inner_keys']:
                    fit(fold['layout'], key, specs, 20261114, 660, fold_dir / 'inner' / key, model_code.STEPS)
                # Read V targets only after all26 candidates across two arms predictions have durable files.
                selected = {}
                for arm in model_code.ARMS:
                    scored = []
                    for candidate in model_code.candidates(arm):
                        errors = []
                        for key in fold['inner_keys']:
                            values = dict(np.load(prepared / fold['layout'] / (key + '.npz'), allow_pickle=False))
                            if candidate['steps'] == 0:
                                positive = np.maximum(values['prior'] + values['base'], 0);pred = positive * (100 / positive.sum())
                            else:
                                row = specs.index(dict(arm=arm, objective=candidate['objective'], rho=candidate['rho']))
                                with np.load(fold_dir / 'inner' / key / f"predictions_{candidate['steps']}.npz", allow_pickle=False) as bank:
                                    pred = bank['prediction'][row]
                            errors.append(float(np.abs(pred[values['held']] - values['target_held']).mean()))
                        scored.append(float(np.mean(errors)))
                    index = min(range(13), key=lambda i: (scored[i], i))
                    selected[arm] = dict(candidate=model_code.candidates(arm)[index], inner_region_MAE=scored)
                dump(fold_dir / 'selection.json', selected)
                for seed in model_code.SEEDS:
                    for steps in (0, *model_code.STEPS):
                        chosen = [v['candidate'] for v in selected.values() if v['candidate']['steps'] == steps]
                        if not chosen:
                            continue
                        dest = fold_dir / 'outer' / str(seed) / str(steps)
                        if steps:
                            final_specs = [{k: item[k] for k in ('arm', 'objective', 'rho')} for item in chosen]
                            fit(fold['layout'], fold['outer_key'], final_specs, seed, steps, dest, (steps,))
                        else:
                            dest.mkdir(parents=True)
                            with np.load(prepared / fold['layout'] / (fold['outer_key'] + '.npz'), allow_pickle=False) as bank:
                                values = {k: bank[k] for k in ('prior', 'base', 'grid_id')}
                            positive = np.maximum(values['prior'] + values['base'], 0);prediction = positive * (100 / positive.sum())
                            np.savez_compressed(dest / 'predictions_0.npz', prediction=np.repeat(prediction[None, :], len(chosen), 0), grid_id=values['grid_id'])
                        dump(dest / 'arm_order.json', [item['arm'] for item in chosen]);outer_states += len(chosen)
                dump(output / 'scientific_progress.json', dict(completed_outer_states=outer_states, required=204, outer_metrics_read=False))
            if outer_states != 204:
                raise RuntimeError('Incomplete required outer states; no complete report')
            budget();accounting.update(status='ALL204_OUTER_STATES_DURABLE_AWAITING_SEPARATE_REPORT', outer_states=outer_states, outer_metrics_computed=False)
        return accounting
    except Exception as error:
        accounting.update(status='FAILED_REVIEW_REQUIRED_NO_RETRY', error=type(error).__name__ + ': ' + str(error))
        raise
    finally:
        accounting.update(wall_seconds=perf_counter() - started, CPU_seconds=process_time() - cpu_started, GPU_execution_attempted=torch is not None, no_CPU_neural_fallback=True, no_automatic_retry=True)
        # CPU receipt publication must survive failed CUDA synchronization or tensor copying.
        dump(output / 'execution_receipt.json', accounting)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['qualification', 'resume-qualification', 'profile', 'science']);parser.add_argument('--bundle', required=True, type=Path);parser.add_argument('--gate', required=True, type=Path);parser.add_argument('--gate-sha256', required=True)
    args = parser.parse_args();bundle = args.bundle.resolve()
    gate = gate_check(bundle, args.gate, args.gate_sha256, args.stage)
    print(json.dumps(execute(bundle, gate, args.stage), ensure_ascii=False))


if __name__ == '__main__':
    main()
