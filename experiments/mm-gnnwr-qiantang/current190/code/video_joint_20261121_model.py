"""MM-GNNWR-VJ1 joint graph. Imported only after a root resource-backed CUDA gate."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

ARMS = ('full', 'no_video')
OBJECTIVES = ('residual', 'share')
RHOS = (0., .1)
STEPS = (110, 330, 660)
SEEDS = (20261114, 20261214, 20261314)
MEDIA_WIDTHS = (14, 4, 8, 11)


def trajectories() -> list[dict[str, Any]]:
    """Return deterministic independent optimization-path order, never outer-result selection."""
    return [dict(arm=a, objective=o, rho=r) for a in ARMS for o in OBJECTIVES for r in RHOS]


def qualification_specs() -> list[dict[str, Any]]:
    """Two preregistered matched paths for the small routing/restart qualification."""
    return [dict(arm=a, objective='share', rho=.1) for a in ('full', 'no_video')]


def candidates(arm: str) -> list[dict[str, Any]]:
    """Zero plus twelve positive candidates; exact tie order is recorded."""
    return [dict(arm=arm, index=0, objective=None, rho=None, steps=0)] + [dict(arm=arm, index=i + 1, objective=o, rho=r, steps=s) for i, (o, r, s) in enumerate((o, r, s) for o in OBJECTIVES for r in RHOS for s in STEPS)]


def load_source(bundle: Path) -> Any:
    """Load a byte-pinned portable C algebra snapshot after the external CUDA gate."""
    path = bundle / 'source_snapshot/c_source_core.py'
    spec = importlib.util.spec_from_file_location('video_joint_C_source', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load pinned C source algebra')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_graph(parent: Any, view: Any, specs: list[dict[str, Any]], seed: int) -> Any:
    """Create independent CUDA parameters, with zero media initialization and common loss."""
    import torch
    from torch import nn
    if view.prior.device.type != 'cuda' or view.nu_origin != 'CUDA_FP32_AUTHORITATIVE':
        raise RuntimeError('VJ graph requires an audited CUDA view and GPU-computed RMS')
    text_weight, _ = parent.ridge_initialization(view)
    initial = parent.source_initial_flat(seed, text_weight, 'joint').to(view.prior.device)

    class JointGraph(nn.Module):
        """Spatially adaptive source heads and supported media share one prediction graph."""

        def __init__(self) -> None:
            super().__init__()
            self.source_flat = nn.Parameter(initial.repeat(len(specs), 1))
            self.media_weights = nn.Parameter(torch.zeros((len(specs), sum(MEDIA_WIDTHS)), device=initial.device, dtype=torch.float32))
            switches = []
            for item in specs:
                arm = item['arm']
                if arm not in ARMS:
                    raise ValueError('Unregistered VJ arm')
                switches.append([1.] * 14 + [float(arm not in ('no_facility_text', 'availability_only'))] * 4 + [float(arm not in ('no_photos', 'availability_only'))] * 8 + [float(arm not in ('no_video', 'availability_only'))] * 11)
            self.register_buffer('media_switch', initial.new_tensor(switches))
            self.register_buffer('image_switch', initial.new_tensor([s['arm'] not in ('no_optical', 'availability_only') for s in specs]))
            self.register_buffer('text_switch', initial.new_tensor([s['arm'] not in ('no_enterprise', 'availability_only') for s in specs]))
            self.register_buffer('adaptive_switch', initial.new_tensor([s['arm'] != 'no_structural_weight_adaptation' for s in specs]))
            self.register_buffer('rho', initial.new_tensor([s['rho'] for s in specs]))

        def forward(self, current_view: Any, media: Any) -> tuple[Any, dict[str, Any]]:
            """Video is an actual tensor input to this forward, not a post-fit prediction fix."""
            if media.shape != (len(current_view.prior), 37) or media.device != self.source_flat.device:
                raise RuntimeError('Wrong media tensor width/device')
            b, image, enterprise = parent.heads(self.source_flat, current_view)
            constant = (parent.unpack(self.source_flat)['coverage.output.bias'][:, None, :] * current_view.anchors[None, :, :]).sum(2)
            b = self.adaptive_switch[:, None] * b + (1 - self.adaptive_switch[:, None]) * constant
            effective = self.media_weights * self.media_switch
            media_parts = {}
            start = 0
            for name, width in zip(('availability', 'facility_text', 'photos', 'video'), MEDIA_WIDTHS, strict=True):
                media_parts[name] = (media[:, start:start + width] @ effective[:, start:start + width].T).T
                start += width
            f = b + self.image_switch[:, None] * image + self.text_switch[:, None] * enterprise
            f = f + sum(media_parts.values())
            return f, dict(structure=b, optical=image, enterprise=enterprise, **media_parts)

        def loss(self, current_view: Any, media: Any) -> tuple[Any, dict[str, Any]]:
            """One train-only objective routes gradients to every enabled modality."""
            f, parts = self(current_view, media)
            index = current_view.train_index
            target = (current_view.residual_train / current_view.nu).float()
            residual = torch.nn.functional.smooth_l1_loss(f[:, index], target[None, :].expand(len(specs), -1), beta=.5, reduction='none').mean(1)
            share_rows = [i for i, s in enumerate(specs) if s['objective'] == 'share']
            data = residual.double()
            if share_rows:
                rows = torch.tensor(share_rows, device=f.device, dtype=torch.long)
                score = current_view.prior[None, :] + current_view.mixed_base[None, :] + (current_view.nu * f[rows]).double()
                shares = parent.normalized_shares(score)
                error = (shares[:, index] - current_view.target_train[None, :]) / current_view.nu.double()
                value = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=.5, reduction='none').mean(1)
                data = torch.index_copy(data, 0, rows, value)
            penalty = .3 * parts['structure'][:, index].square().mean(1) + self.image_switch * .2 * parts['optical'][:, index].square().mean(1)
            penalty = penalty + self.text_switch * .3 * parent.unpack(self.source_flat)['text.weight'].square().sum(1)
            penalty = penalty + .3 * (self.media_weights * self.media_switch).square().sum(1)
            loss = data + self.rho * penalty
            if not torch.isfinite(loss).all():
                raise FloatingPointError('Nonfinite VJ objective; preserve all paths, stop')
            return loss, parts

        def predict(self, current_view: Any, media: Any) -> Any:
            """Query uses only the new eligible GWR reference plus the common joint correction."""
            f, _ = self(current_view, media)
            return parent.normalized_shares(current_view.prior[None, :] + current_view.query_base[None, :] + (current_view.nu * f).double())

    return JointGraph()
