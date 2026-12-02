"""No-update primitives for registered MM-GNNWR-J preparation.

This module has no training loop, optimizer construction or device fallback.
The CPU preparation caller may evaluate synthetic forward/gradient fixtures;
any later optimizer step requires a separately authorized CUDA entry point.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from hashlib import sha256
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


ARMS = ("coverage", "satellite", "poi", "joint")
OBJECTIVES = ("residual", "share")
RHOS = (0.0, 0.1)
CHECKPOINTS = (110, 330, 660)
SEEDS = (20261114, 20261214, 20261314)
RIDGE_LAMBDA = 0.3
SMOOTH_L1_BETA = 0.5
OPTIMIZER_SETTINGS = dict(lr=0.004, betas=(0.9, 0.999), eps=1e-8,
                          weight_decay=0.01, amsgrad=False, maximize=False)
PARAMETER_SLICES = {
    "coverage.hidden.weight": (0, 416, (32, 13)),
    "coverage.hidden.bias": (416, 448, (32,)),
    "coverage.output.weight": (448, 640, (6, 32)),
    "coverage.output.bias": (640, 646, (6,)),
    "optical.hidden.weight": (646, 1894, (32, 39)),
    "optical.hidden.bias": (1894, 1926, (32,)),
    "optical.output.weight": (1926, 1958, (1, 32)),
    "optical.output.bias": (1958, 1959, (1,)),
    "text.weight": (1959, 2067, (108,)),
}
STORED_PARAMETERS = 2067
EFFECTIVE_PARAMETERS = dict(coverage=646, satellite=1959, poi=754, joint=2067)


@dataclass(frozen=True)
class Trajectory:
    """One independent arm/objective/regularizer path, not a checkpoint."""

    arm: str
    objective: str
    rho: float

    def __post_init__(self) -> None:
        if self.arm not in ARMS or self.objective not in OBJECTIVES or self.rho not in RHOS:
            raise ValueError("Unregistered trajectory")

    @property
    def identity(self) -> str:
        return f"{self.arm}__{self.objective}__rho{self.rho:g}"


def trajectories() -> tuple[Trajectory, ...]:
    """Return the frozen 16-path order."""
    return tuple(Trajectory(a, o, r) for a in ARMS for o in OBJECTIVES for r in RHOS)


def candidates() -> list[dict[str, Any]]:
    """Return 52 labelled identities, with index zero separately in every arm."""
    result = []
    for arm in ARMS:
        result.append(dict(arm=arm, index=0, identity=f"{arm}__zero", objective=None,
                           rho=None, steps=0, trajectory=None))
        index = 1
        for objective in OBJECTIVES:
            for rho in RHOS:
                path = Trajectory(arm, objective, rho)
                for steps in CHECKPOINTS:
                    result.append(dict(arm=arm, index=index, identity=f"{path.identity}__step{steps}",
                                       objective=objective, rho=rho, steps=steps,
                                       trajectory=path.identity))
                    index += 1
    return result


@dataclass(frozen=True)
class TrainView:
    """Frozen known-domain features plus T-only labels and residuals.

    No held-target field exists. Prior/query/mixed anchors and train targets
    preserve archived FP64; source feature graph and residual RMS use FP32.
    """

    identity: str
    coverage_design: Tensor
    optical_design: Tensor
    text_design: Tensor
    anchors: Tensor
    image_present: Tensor
    train_index: Tensor
    prior: Tensor
    query_base: Tensor
    mixed_base: Tensor
    target_train: Tensor
    residual_train: Tensor
    nu: Tensor
    nu_origin: str = "CPU_FP32_DIAGNOSTIC"

    def moved(self, device: torch.device | str) -> TrainView:
        """Move explicitly and establish the device's unique source FP32 RMS.

        A later authorized CUDA caller must call this before ridge initialization
        and retain the resulting nu for all trajectories/checkpoints. Merely
        transferring a previously reduced CPU scalar is deliberately avoided.
        This method itself is not a launch authorization or a training entry.
        """
        values = {f.name: (getattr(self, f.name).to(device) if isinstance(getattr(self, f.name), Tensor)
                           else getattr(self, f.name)) for f in fields(self)}
        residual = values["residual_train"]
        values["nu"] = residual.square().mean().sqrt().clamp_min(1e-6).detach()
        values["nu_origin"] = f"{residual.device.type.upper()}_FP32_" + (
            "AUTHORITATIVE" if residual.device.type == "cuda" else "DIAGNOSTIC")
        return TrainView(**values)

    def digest(self) -> str:
        """Fingerprint the exact optimization interface, including T-only labels."""
        h = sha256(self.identity.encode("utf-8"))
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, Tensor):
                array = value.detach().cpu().contiguous().numpy()
                h.update(item.name.encode("utf-8"))
                h.update(str(array.dtype).encode("ascii"))
                h.update(str(array.shape).encode("ascii"))
                h.update(array.tobytes())
        return h.hexdigest()


def make_train_view(*, identity: str, structure: np.ndarray, coverage: np.ndarray,
                    text: np.ndarray, image: np.ndarray, anchors: np.ndarray,
                    text_present: np.ndarray, prior: np.ndarray, query_base: np.ndarray,
                    train_mask: np.ndarray, target_train: np.ndarray,
                    residual_train: np.ndarray) -> TrainView:
    """Build the source graph without accepting a full target vector.

    Inputs must already be the frozen fold-processed arrays. This function fits
    no scaler, GWR or neural model. The mixed T anchor is recovered algebraically
    from only eligible labels, rather than using the self-query GWR surface.
    """
    n = len(prior)
    matrices = dict(structure=(structure, 7), coverage=(coverage, 6), text=(text, 18),
                    image=(image, 32), anchors=(anchors, 6))
    for name, (array, width) in matrices.items():
        if array.shape != (n, width) or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Invalid source FP32 {name}")
    if train_mask.dtype != np.bool_ or train_mask.shape != (n,) or not train_mask.any():
        raise ValueError("Invalid nonempty training mask")
    nt = int(train_mask.sum())
    if target_train.shape != (nt,) or residual_train.shape != (nt,):
        raise ValueError("Only length-|T| target and residual vectors are accepted")
    if residual_train.dtype != np.float32:
        raise ValueError("Residual RMS must use the archived FP32 residual")
    for name, array in (("prior", prior), ("query_base", query_base), ("target_train", target_train)):
        if array.dtype != np.float64 or not np.isfinite(array).all():
            raise ValueError(f"Invalid archived FP64 {name}")
    if prior.shape != (n,) or query_base.shape != (n,) or not np.isfinite(residual_train).all():
        raise ValueError("Invalid anchor/residual shape or value")
    if text_present.shape != (n,) or not np.isin(text_present, [False, True]).all():
        raise ValueError("Invalid fixed text-present mask")
    to32 = lambda a: torch.from_numpy(np.array(a, dtype=np.float32, copy=True))
    x, c, t, im, an = (to32(matrices[name][0]) for name in ("structure", "coverage", "text", "image", "anchors"))
    present = to32(text_present)
    interaction = (t[:, :, None] * an[:, None, :-1]).flatten(1) * 0.25
    design = torch.cat((t, interaction), dim=1) * present[:, None]
    residual = to32(residual_train)
    nu = residual.square().mean().sqrt().clamp_min(1e-6).detach()
    mixed = query_base.copy()
    mixed[train_mask] = target_train - prior[train_mask] - residual_train.astype(np.float64)
    result = TrainView(identity=identity, coverage_design=torch.cat((x, c), dim=1),
        optical_design=torch.cat((im, x), dim=1), text_design=design, anchors=an,
        image_present=(im != 0).any(1).to(torch.float32),
        train_index=torch.from_numpy(np.flatnonzero(train_mask)),
        prior=torch.from_numpy(prior.copy()), query_base=torch.from_numpy(query_base.copy()),
        mixed_base=torch.from_numpy(mixed), target_train=torch.from_numpy(target_train.copy()),
        residual_train=residual, nu=nu)
    for item in fields(result):
        value = getattr(result, item.name)
        if isinstance(value, Tensor) and (value.requires_grad or not torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite or trainable fixed input: {item.name}")
    return result


def view_from_bank(bank: Any, key: str, identity: str) -> TrainView:
    """Slice only T labels from a frozen archive; never expose held targets."""
    train = bank[f"{key}_train"]
    return make_train_view(identity=identity,
        structure=bank[f"{key}_x0"], coverage=bank[f"{key}_x1"],
        text=bank[f"{key}_x2"], image=bank[f"{key}_x3"], anchors=bank[f"{key}_anchor"],
        text_present=bank["text_present"], prior=bank["prior"], query_base=bank[f"{key}_base"],
        train_mask=train, target_train=bank["target"][train], residual_train=bank[f"{key}_y"][train])


class SourceSpatialWeights(nn.Module):
    """Exact source layer sizes, ordering, tanh and zero output initialization."""

    def __init__(self, inputs: int, output: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, 32), nn.Tanh(), nn.Linear(32, output))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        """Apply source spatial-weight network."""
        return self.layers(x)


def ridge_initialization(view: TrainView) -> tuple[Tensor, dict[str, float]]:
    """Solve the one fixed train-only normalized text ridge, without fitting NN."""
    # The scientific CUDA adapter must first establish CUDA FP32 nu. Only this
    # small non-neural solve runs on CPU; the normalized response uses that nu.
    design = view.text_design[view.train_index].double().cpu()
    response = (view.residual_train / view.nu).double().cpu()
    gram = design.T @ design / len(design)
    matrix = gram + RIDGE_LAMBDA * torch.eye(108, dtype=torch.float64)
    rhs = design.T @ response / len(design)
    coefficient = torch.linalg.solve(matrix, rhs)
    relative = torch.linalg.vector_norm(matrix @ coefficient-rhs) / torch.linalg.vector_norm(rhs).clamp_min(1e-300)
    if not torch.isfinite(coefficient).all() or relative > 1e-10:
        raise ValueError("Invalid fixed ridge initialization")
    return coefficient.float(), dict(relative_solve_residual=float(relative),
                                      coefficient_l2=float(torch.linalg.vector_norm(coefficient)))


def source_initial_flat(seed: int, text_weight: Tensor, arm: str) -> Tensor:
    """Mirror each source head's independent CPU seed reset, with no RNG side effect."""
    if arm not in ARMS or text_weight.shape != (108,):
        raise ValueError("Invalid arm or text initialization")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        cov = SourceSpatialWeights(13, 6)
        torch.random.default_generator.manual_seed(seed)
        optical = SourceSpatialWeights(39, 1)
    pieces = [p.detach().flatten() for p in cov.parameters()]
    pieces.extend(p.detach().flatten() for p in optical.parameters())
    pieces.append(text_weight.detach().cpu().float() if arm in ("poi", "joint") else torch.zeros(108))
    flat = torch.cat(pieces)
    if flat.shape != (STORED_PARAMETERS,) or not torch.isfinite(flat).all():
        raise ValueError("Invalid source initialization")
    return flat


def unpack(flat: Tensor) -> dict[str, Tensor]:
    """Expose disjoint M-by-parameter views without copying/parameter sharing."""
    if flat.ndim == 1:
        flat = flat[None, :]
    if flat.ndim != 2 or flat.shape[1] != STORED_PARAMETERS:
        raise ValueError("Expected M by 2067 parameter tensor")
    return {name: flat[:, start:stop].reshape((len(flat),) + shape)
            for name, (start, stop, shape) in PARAMETER_SLICES.items()}


def heads(flat: Tensor, view: TrainView) -> tuple[Tensor, Tensor, Tensor]:
    """Compute M independent source-compatible b/i/t heads over known domain."""
    p = unpack(flat)
    dtype = flat.dtype
    cov = view.coverage_design.to(dtype)
    optical = view.optical_design.to(dtype)
    text = view.text_design.to(dtype)
    anchors = view.anchors.to(dtype)
    hidden = torch.tanh(torch.matmul(cov, p["coverage.hidden.weight"].transpose(1, 2))
                        + p["coverage.hidden.bias"][:, None, :])
    local_weights = torch.bmm(hidden, p["coverage.output.weight"].transpose(1, 2))
    local_weights = local_weights + p["coverage.output.bias"][:, None, :]
    b = (local_weights * anchors[None, :, :]).sum(2)
    optical_hidden = torch.tanh(torch.matmul(optical, p["optical.hidden.weight"].transpose(1, 2))
                                + p["optical.hidden.bias"][:, None, :])
    i = (torch.bmm(optical_hidden, p["optical.output.weight"].transpose(1, 2))
         + p["optical.output.bias"][:, None, :]).squeeze(2) * view.image_present[None, :]
    t = torch.matmul(text, p["text.weight"].T).T
    return b, i, t


def arm_switches(specs: tuple[Trajectory, ...], like: Tensor) -> tuple[Tensor, Tensor]:
    """Return immutable content switches, retaining coverage in every arm."""
    image = like.new_tensor([s.arm in ("satellite", "joint") for s in specs])
    text = like.new_tensor([s.arm in ("poi", "joint") for s in specs])
    return image, text


def normalized_shares(score: Tensor) -> Tensor:
    """ReLU clip and normalize each model independently to 100 percentage points.

    Invalid mass/nonfinite predictions fail explicitly. At exactly zero, ReLU
    uses zero subgradient. There is no epsilon denominator or rescued surface.
    """
    positive = torch.relu(score)
    mass = positive.sum(dim=-1, keepdim=True)
    valid = torch.isfinite(score).all() & torch.isfinite(mass).all() & (mass > 0).all()
    if not bool(valid):
        raise ValueError("Nonfinite or nonpositive allocation mass")
    return positive * (100.0 / mass)


def correction(flat: Tensor, view: TrainView, specs: tuple[Trajectory, ...]) -> Tensor:
    """Return M-by-domain dimensionless correction, with fixed content masks."""
    b, i, t = heads(flat, view)
    if len(b) != len(specs):
        raise ValueError("One independent trajectory spec is required per parameter slice")
    im, tx = arm_switches(specs, b)
    return b + im[:, None]*i + tx[:, None]*t


def query_shares(flat: Tensor, view: TrainView, specs: tuple[Trajectory, ...]) -> Tensor:
    """Predict using query GWR at all cells, never the mixed training anchor."""
    f = correction(flat, view, specs)
    # Multiply in source FP32 before promotion, matching source correction dtype.
    pp_correction = view.nu * f
    return normalized_shares(view.prior[None, :] + view.query_base[None, :] + pp_correction.double())


def training_losses(flat: Tensor, view: TrainView,
                    specs: tuple[Trajectory, ...]) -> tuple[Tensor, dict[str, Tensor]]:
    """Return a vector of independent dimensionless objective+penalty losses.

    The caller must SUM this vector before backward, never mean over models.
    Only T labels exist in the API; non-T features can affect the share
    denominator as in the declared known-domain allocation setting.
    """
    b, i, t = heads(flat, view)
    if len(b) != len(specs):
        raise ValueError("Trajectory count differs from parameter slices")
    im, tx = arm_switches(specs, b)
    f = b + im[:, None]*i + tx[:, None]*t
    idx = view.train_index
    target = (view.residual_train / view.nu).to(flat.dtype)
    residual_loss = F.smooth_l1_loss(f[:, idx], target[None, :].expand(len(specs), -1),
                                   beta=SMOOTH_L1_BETA, reduction="none").mean(1)
    share_rows = [model for model, spec in enumerate(specs) if spec.objective == "share"]
    data_loss_tensor = residual_loss
    if share_rows:
        share_index = torch.tensor(share_rows, device=f.device, dtype=torch.int64)
        score = view.prior[None, :] + view.mixed_base[None, :] + (view.nu*f[share_index]).double()
        allocation = normalized_shares(score)
        normalized_error = (allocation[:, idx]-view.target_train[None, :]) / view.nu.double()
        share_loss = F.smooth_l1_loss(normalized_error, torch.zeros_like(normalized_error),
                                      beta=SMOOTH_L1_BETA, reduction="none").mean(1)
        data_loss_tensor = torch.index_copy(residual_loss.double(), 0, share_index, share_loss)
    w = unpack(flat)["text.weight"]
    penalty = (0.3*b[:, idx].square().mean(1) + im*0.2*i[:, idx].square().mean(1)
               + tx*RIDGE_LAMBDA*w.square().sum(1))
    rho = b.new_tensor([s.rho for s in specs])
    losses = data_loss_tensor + rho*penalty
    if not torch.isfinite(losses).all():
        raise ValueError("Nonfinite joint objective")
    return losses, dict(data=data_loss_tensor, regularizer=penalty,
                        dimensionless_correction=f, coverage=b, optical=i, text=t)


def parameter_digest(flat: Tensor) -> str:
    """Hash a parameter fixture/state without modifying it."""
    return sha256(flat.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main() -> None:
    """Explicitly decline any fit when this primitives module is invoked."""
    raise SystemExit("No training entry point: use the registered no-update preparation checker.")


if __name__ == "__main__":
    main()
