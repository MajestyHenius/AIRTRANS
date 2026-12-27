"""Frozen CPU reference inference for the oblique GRACO VLP-16 setup."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_propagation
from scipy.special import expit

from ..architecture import INVALID_FILL, MAE
from .geometry import InsufficientSupport, fit_plane
from .grid import organize, unpack

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "graco"


def load_model():
    """Load the GRACO03-adapted MAE, preserving the caller's CPU RNG state."""
    with torch.random.fork_rng(devices=[]):
        model = MAE(16, 64, 4, 128, 4, 4)
    state = torch.load(MODEL_DIR / "mae.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def _residual(r, base, valid, model, stats, seed):
    """Average overlapping windows within each scale, then across scales."""
    h, w = r.shape
    log_rho = np.zeros_like(r, dtype=float)
    log_rho[valid] = np.log(np.maximum(r[valid] / np.maximum(base[valid], 1e-3), 1e-3))
    total = np.zeros_like(log_rho)
    scales = np.zeros_like(r, dtype=np.int32)
    for scale in (1, 2, 4):
        width, stride = 64 * scale, 32 * scale
        sums = np.zeros_like(total)
        counts = np.zeros_like(scales)
        for start in range(-stride, w, stride):
            lo, hi = max(0, start), min(w, start + width)
            dst = slice(lo - start, hi - start)
            x = np.zeros((h, width))
            m = np.zeros((h, width), bool)
            x[:, dst], m[:, dst] = log_rho[:, lo:hi], valid[:, lo:hi]
            n = m.reshape(h, 64, scale).sum(2)
            seen = n > 0
            if seen.sum() < 32:
                continue
            pooled = x.reshape(h, 64, scale).sum(2) / np.maximum(n, 1)
            z = np.full((h, 64), INVALID_FILL, np.float32)
            z[seen] = (pooled[seen] - stats["mu"]) / stats["sd"]
            torch.random.default_generator.manual_seed(seed + scale * 100000 + start + stride)
            anomaly = model.masked_anomaly(torch.from_numpy(z)[None, None])[0].numpy()
            patch_map = anomaly.reshape(4, 16, 4, 4).transpose(0, 2, 1, 3).reshape(h, 64)
            dense = np.repeat(patch_map, scale, axis=1)[:, dst]
            eligible = valid[:, lo:hi] & np.isfinite(dense)
            sums[:, lo:hi] += np.where(eligible, dense, 0)
            counts[:, lo:hi] += eligible
        total += sums / np.maximum(counts, 1)
        scales += counts > 0
    return total / np.maximum(scales, 1), scales > 0


def _readout(features, valid):
    head = json.loads((MODEL_DIR / "old_joint.json").read_text(encoding="utf-8"))
    x = features[..., head["indices"]][valid]
    z = np.clip((x - head["mean"]) / head["std"], -10, 10)
    prob = np.full(valid.shape, np.nan, np.float32)
    prob[valid] = expit(z @ np.asarray(head["coefficient"])[0] + head["intercept"][0])
    cfg = head["decoder"]
    foreground = binary_propagation(
        valid & (prob >= cfg["seed"]), structure=np.ones((3, 3), bool),
        mask=valid & (prob >= cfg["grow"]),
    )
    # The fixed GRACO minimum component size is one cell.
    return np.where(valid, foreground.astype(np.int8), -1), prob


def predict(grid, fraction, model=None):
    """Return output arrays in source-record order plus fit diagnostics.

    fraction is a [0,1] sweep position used solely to reproduce the mask seed.
    input_scope is the geometric evaluation domain before reference masking.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0,1]")
    r, xyz, ids, slots = unpack(grid)
    cfg = json.loads((MODEL_DIR / "runtime.json").read_text(encoding="utf-8"))
    prior = np.asarray(cfg["background_direction"])
    lengths = np.linalg.norm(xyz, axis=2)
    rays = np.divide(xyz, lengths[..., None], out=np.zeros_like(xyz, dtype=float),
                     where=lengths[..., None] > 0)
    observed = (r > 1) & (r < 100)
    fit_mask = observed & (rays @ prior >= np.cos(np.radians(45)))
    # Preserve the double-precision evaluation rule independently of the fit mask.
    coords = xyz.astype(float)
    dist = np.linalg.norm(coords, axis=2)
    u = np.divide(coords, dist[..., None], out=np.zeros_like(coords), where=dist[..., None] > 0)
    angle = np.degrees(np.arccos(np.clip(u @ prior, -1, 1)))
    scope = (dist > 1) & (dist <= 50) & (angle <= 45)
    output = dict(point_id=ids, input_scope=scope.ravel()[slots],
                  pred=np.full(len(ids), -1, np.int8), score=np.full(len(ids), np.nan, np.float32))
    seed = 10000 + int(100 * fraction)
    info = dict(mask_seed=seed, fit_domain_points=int(fit_mask.sum()),
                scope_points=int(scope.sum()), status="unavailable")
    try:
        a, support = fit_plane(xyz[fit_mask], prior)
    except InsufficientSupport as exc:
        return output, dict(info, reason=str(exc))

    inv = rays @ a
    base = 1 / np.maximum(inv, 1e-6)
    valid = observed & (inv > 1e-6)
    if model is None:
        model = load_model()
    with torch.random.fork_rng(devices=[]):
        anomaly, covered = _residual(r, base, valid, model, cfg["normalization"], seed)

    rho = r / base
    distance = (1 - rho) / np.linalg.norm(a)
    # Column 1 is retained for feature schema compatibility. The paper head
    # selects columns 0 and 2: log residual and transformed metric departure.
    features = np.stack([np.log10(np.maximum(anomaly, 1e-9)),
                         np.log10(np.maximum(rho, 1e-4)), np.arcsinh(distance)], -1)
    valid &= covered & np.isfinite(features).all(2)
    pred, score = _readout(features, valid)
    output.update(pred=pred.ravel()[slots], score=score.ravel()[slots])
    info.update(inverse_plane_vector=a.tolist(), sample_consensus=support)
    if valid.any():
        info["status"] = "available"
    else:
        info["reason"] = "no_supported_windows"
    return output, info
