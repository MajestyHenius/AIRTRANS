"""NTU-VIRAL single-sweep inference and archived-feature replay.

Input NPZ: R (16 x M, metres), or features (16 x M x 2) and valid (16 x M).
The two saved channels are log10(A) and log10(rho), in that order.
Optionally supply a row-major point_id array. Outputs use -1 for abstentions,
0 for ground and 1 for foreground, before any scoring crop.

The SBS02 checkpoint is provided for development. The fixed fold-2 readout
is a transfer configuration, not four-fold out-of-fold evaluation on SBS02.
"""

import argparse
import hashlib
import json
from pathlib import Path
from functools import lru_cache
import warnings

import numpy as np
from scipy.ndimage import binary_propagation, label
from scipy.special import expit

_MODELS = Path(__file__).resolve().parents[1] / "models" / "ntu"
_NAMES = ("eee_03", "rtp_02", "sbs_02")


@lru_cache(maxsize=1)
def _config():
    path = _MODELS / "calibration.json"
    if not path.is_file():
        raise FileNotFoundError("Missing NTU parameters. Check your copy with python -m airtrans.check")
    return json.loads(path.read_text(encoding="utf-8"))


class NoSupport(ValueError):
    """An observed sweep has too few usable columns to fit a support surface."""


def predict(features, valid):
    """Apply the frozen SBS02 fold-2 head to one native feature matrix."""
    x = np.asarray(features)
    v = np.asarray(valid)
    if x.ndim != 3 or x.shape[0] != 16 or x.shape[-1] != 2 or v.shape != x.shape[:2]:
        raise ValueError("Expected features (16, M, 2) and valid (16, M)")
    if v.dtype != np.bool_ and not np.isin(v, [0, 1]).all():
        raise ValueError("valid must contain only 0 or 1")
    v = v.astype(bool) & np.isfinite(x).all(axis=-1)
    head = _config()["fold2"]
    z = np.clip((x[v] - head["mean"]) / head["std"], -10, 10)
    probability = np.zeros(v.shape)
    probability[v] = expit(z @ np.asarray(head["coefficient"])[0] + head["intercept"][0])
    neighbors = np.ones((3, 3), dtype=bool)
    grown = binary_propagation(
        v & (probability >= 0.95), structure=neighbors, mask=v & (probability >= 0.50)
    )
    components, _ = label(grown, structure=neighbors)
    keep = np.bincount(components.ravel()) >= 6
    keep[0] = False
    return np.where(v, keep[components], -1).astype(np.int8)


def fit_reference(ranges, sequence, frame):
    """Fit the separable cosine profile and empirical ring factors on this sweep."""
    profile = _config()["profiles"][sequence]
    width = profile["width"]
    r = np.asarray(ranges, dtype=np.float32)
    if r.shape != (16, width):
        raise ValueError(f"{sequence} expects a native (16, {width}) range matrix")
    phi = np.arange(width) * 2 * np.pi / width
    design = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    central = np.zeros(width, dtype=bool)
    central[slice(*profile["fit_columns"])] = True
    prior = phi[profile["center"]]
    central &= np.cos(phi - prior) > 0.4
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        p = np.nanmedian(np.where((r > 1) & (r < 60), r, np.nan), axis=0)
    usable = central & np.isfinite(p)
    columns = np.flatnonzero(usable)
    if columns.size < 2:
        raise NoSupport("Fewer than two usable columns")

    # The original EEE03/RTP02 fits shared a sequential PCG64 stream.
    # Reuse its per-sweep state so reruns can process frames out of order.
    rng = np.random.default_rng(420000 + int(frame))
    state = profile["fit_rng_by_frame"].get(str(int(frame)))
    if state is not None:
        rng.bit_generator.state = state
    best_count = 0
    inliers = None
    for _ in range(160):
        cols = rng.choice(columns, 2, replace=False)
        if abs(np.linalg.det(design[cols])) < 0.2:
            continue
        ab = np.linalg.solve(design[cols], 1 / p[cols])
        phase = np.arctan2(ab[1], ab[0])
        if np.cos(phase - prior) < np.cos(np.radians(25)) or not 1 < 1 / np.linalg.norm(ab) < 50:
            continue
        accepted = usable & (np.abs(p * (design @ ab) - 1) < 0.04)
        count = int(accepted.sum())
        if count > best_count:
            best_count, inliers = count, accepted
    if inliers is None:
        raise NoSupport("No admissible reference hypothesis")
    for _ in range(3):
        if inliers.sum() < 2:
            raise NoSupport("Insufficient consensus for refinement")
        ab = np.linalg.lstsq(design[inliers], 1 / p[inliers], rcond=None)[0]
        inliers = usable & (np.abs(p * (design @ ab) - 1) < 0.04)
    inv = design @ ab
    supported = (inv > 1 / 100) & (np.mean((r > 1) & (r < 100), axis=0) > 0.3)
    baseline = np.broadcast_to(1 / np.maximum(inv, 1e-4), r.shape).copy()
    for row in range(16):
        good = inliers & (r[row] > 1) & (r[row] < 100)
        ratios = r[row, good] * inv[good]
        ratios = ratios[np.abs(ratios - 1) < 0.12]
        if ratios.size > 20:
            baseline[row] *= np.median(ratios)
    return baseline, supported


def load_model(sequence):
    """Load a sequence-specific MAE on CPU, verifying its archived digest."""
    import torch
    from .architecture import MAE

    profile = _config()["profiles"][sequence]
    path = _MODELS / f"{sequence}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != profile["model_sha256"]:
        raise ValueError(f"Checkpoint digest mismatch for {sequence}")
    with torch.random.fork_rng(devices=[]):
        model = MAE(16, 64, 4, 128, 4, 4)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def _residuals(windows, model, frame):
    """Batch 16 independent masks per window, in window-major order on CPU."""
    import torch

    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10000 + int(frame))
        x = torch.from_numpy(np.stack(windows))[:, None].repeat_interleave(16, dim=0)
        target = model.pe.to_patches(x)
        rec, masked = model(x, 0.5)
        rows = torch.arange(len(x))[:, None]
        errors = torch.zeros_like(target)
        counts = torch.zeros(target.shape[:2])
        errors[rows, masked] = (rec[rows, masked] - target[rows, masked]).square()
        counts[rows, masked] = 1
        total = errors.reshape(len(windows), 16, 64, 16).sum(dim=1)
        count = counts.reshape(len(windows), 16, 64).sum(dim=1).clamp(min=1)
        return (total / count[..., None]).numpy()


def extract_features(ranges, sequence, frame, model=None):
    """Estimate rho, then compute the frozen masked reconstruction feature."""
    profile = _config()["profiles"][sequence]
    r = np.asarray(ranges, dtype=np.float32)
    baseline, support = fit_reference(r, sequence, frame)
    usable = (r >= 1) & (r <= 100) & support[None, :]
    logged = np.log(np.maximum(r / np.maximum(baseline, 1e-3), 1e-3))
    z = np.full(r.shape, -5, dtype=np.float32)
    z[usable] = (logged[usable] - profile["mean_log_rho"]) / profile["std_log_rho"]
    spans = [slice(j, j + 64) for j in range(0, r.shape[1], 64)]
    spans = [s for s in spans if usable[:, s].mean() > 0.30]
    if not spans:
        raise NoSupport("No 16 x 64 window passed the occupancy gate")
    if model is None:
        model = load_model(sequence)
    residuals = _residuals([z[:, s] for s in spans], model, frame)
    anomaly = np.zeros(r.shape, dtype=np.float32)
    covered = np.zeros(r.shape, dtype=bool)
    for s, err in zip(spans, residuals):
        patch_ok = usable[:, s].reshape(4, 4, 16, 4).mean(axis=(1, 3)) > 0.30
        covered[:, s] = patch_ok.repeat(4, axis=0).repeat(4, axis=1)
        anomaly[:, s] = err.reshape(4, 16, 4, 4).transpose(0, 2, 1, 3).reshape(16, 64)
    valid = (r > 1) & (r <= 25) & support[None, :] & covered & np.isfinite(anomaly)
    log_a = np.log10(np.maximum(anomaly, 1e-9)).astype(np.float32)
    log_rho = np.log10(np.maximum(r / np.maximum(baseline, 1e-4), 1e-4)).astype(np.float32)
    return np.stack([log_a, log_rho], axis=-1), valid


def predict_range(ranges, sequence, frame, model=None):
    """Predict one native NTU sweep. Reuse load_model(sequence) across sweeps."""
    try:
        features, valid = extract_features(ranges, sequence, frame, model)
    except NoSupport as exc:
        warnings.warn(f"All cells abstained: {exc}", RuntimeWarning, stacklevel=2)
        return np.full(np.shape(ranges), -1, dtype=np.int8)
    return predict(features, valid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sequence", choices=_NAMES)
    parser.add_argument("--frame", type=int)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("Choose an unused output .npz path")
    with np.load(args.input, allow_pickle=False) as data:
        frame = int(data["frame"].item()) if "frame" in data else args.frame
        if args.frame is not None and args.frame != frame:
            parser.error("--frame does not match the stored frame")
        if args.sequence is not None:
            if "R" not in data or frame is None or frame < 0:
                parser.error("--sequence requires R and a nonnegative frame in the file or --frame")
            import torch
            torch.set_num_threads(min(torch.get_num_threads(), 4))
            pred = predict_range(data["R"], args.sequence, frame)
        elif "features" in data and "valid" in data:
            pred = predict(data["features"], data["valid"])
        elif "raw_features" in data and "raw_valid" in data:
            pred = predict(data["raw_features"], data["raw_valid"])
        else:
            parser.error("Supply features and valid, or R with --sequence and a frame")
        ids = data["point_id"].ravel() if "point_id" in data else np.arange(pred.size)
        if ids.dtype.kind not in "iu" or ids.size != pred.size or np.unique(ids).size != pred.size:
            parser.error("point_id must hold one distinct integer per native cell")
        stamp = data["message_time_ns"] if "message_time_ns" in data else None
    result = dict(point_id=ids, pred=pred.ravel(), shape=np.asarray(pred.shape))
    if stamp is not None:
        result["message_time_ns"] = stamp
    if frame is not None:
        result["frame"] = frame
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **result)
    print(f"{args.output} | ground {np.sum(pred == 0)} | foreground {np.sum(pred == 1)}"
          f" | no prediction {np.sum(pred == -1)}")


if __name__ == "__main__":
    main()
