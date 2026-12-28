"""Score one sequence on reader-supplied references in the native firing grid."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from .records import aligned

COUNTS = "TN FP FN TP U0 U1 refBC predBC hitPred hitRef".split()


def pooled(rows):
    """Pool confusion and matched contour counts before taking ratios."""
    tn, fp, fn, tp, u0, u1, ref, pred, mp, mr = [
        sum(int(row[k]) for row in rows) for k in COUNTS
    ]
    n = tn + fp + fn + tp + u0 + u1
    if n == 0:
        raise ValueError("No labeled returns in the scoring domain")
    full = u0 + u1 == 0
    fn_eff = fn + u1
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = bf1 = None
    if full and (tp + fn) and (tn + fp):
        mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    if full and ref and (tp + fn) and (tn + fp):
        bf1 = 200 * mp * mr / (mp * ref + mr * pred) if mp * mr else 0.0

    def pct(num, den):
        return 100 * num / den if den else None

    return dict(Precision=pct(tp, tp + fp), Recall=pct(tp, tp + fn_eff),
                F1=pct(2 * tp, 2 * tp + fp + fn_eff), MCC=mcc, BF1=bf1,
                IoU=pct(tp, tp + fp + fn_eff), FP=fp, FN=fn,
                coverage=1 - (u0 + u1) / n)


def boundary(y, interior):
    contour = np.zeros_like(interior)
    for dy, dx in ((0, 1), (1, 0), (1, 1)):
        part = np.s_[:y.shape[0] - dy, :y.shape[1] - dx]
        contour[part] |= y[part] != y[dy:, dx:]
    return contour & interior


def counts(pred, ref):
    known = ref >= 0
    emitted = known & (pred >= 0)
    cm = np.bincount(2 * ref[emitted] + pred[emitted], minlength=4)
    missing = np.bincount(ref[known & ~emitted], minlength=2)
    interior = binary_erosion(known, structure=np.ones((5, 5)))
    g, p = boundary(ref, interior), boundary(pred, interior)
    vals = [*cm, *missing, g.sum(), p.sum(), (p & binary_dilation(g)).sum(),
            (g & binary_dilation(p)).sum()]
    return dict(zip(COUNTS, map(int, vals)))


def score(scan, prediction, reference, domain):
    pred = aligned(scan, prediction, "pred")
    ref = aligned(scan, reference, "label")
    xyz = scan["xyz"].astype(np.float64).reshape(len(pred), 3)
    dist = np.linalg.norm(xyz, axis=1)
    if domain == "graco":
        from .graco import MODEL_DIR
        from .graco.grid import organize
        grid = organize(scan)
        slots = grid["raw_to_slot"]
        shape = grid["R"].shape
        prior = json.loads((MODEL_DIR / "runtime.json").read_text(encoding="utf-8"))["background_direction"]
        rays = np.divide(xyz, dist[:, None], out=np.zeros_like(xyz), where=dist[:, None] > 0)
        cone = np.degrees(np.arccos(np.clip(rays @ prior, -1, 1))) <= 45
        scope = (dist > 1) & (dist <= 50) & cone
    elif domain in ("ntu", "sbs02"):
        shape = scan["R"].shape
        if len(shape) != 2 or shape[0] != 16 or math.prod(shape) != len(pred):
            raise ValueError("Expected an organized NTU scan with 16 rows")
        slots = np.arange(len(pred))
        angle = 60 if domain == "sbs02" else 45
        scope = (dist > 1) & (dist <= 25) & (xyz[:, 1] >= dist * np.cos(np.radians(angle)))
    else:
        raise ValueError("Unknown scoring domain")
    y, p = np.full(shape, -1, np.int8), np.full(shape, -1, np.int8)
    y.ravel()[slots[scope]] = ref[scope]
    p.ravel()[slots] = pred
    row = counts(p, y)
    row.update(scope=int(scope.sum()), unlabeled_in_cone=int(np.sum(scope & (ref < 0))),
               labeled=int(np.sum(y >= 0)))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("ntu", "graco", "sbs02"))
    parser.add_argument("--case", nargs=3, type=Path, action="append", required=True,
                        metavar=("SWEEP", "PREDICTION", "REFERENCE"))
    args = parser.parse_args()
    rows, seen = [], set()
    for sweep, output, labels in args.case:
        with np.load(sweep, allow_pickle=False) as scan, np.load(output, allow_pickle=False) as pred, \
                np.load(labels, allow_pickle=False) as ref:
            key = int(scan["message_time_ns"]) if "message_time_ns" in scan else sweep.resolve()
            if key in seen:
                parser.error("Supply each sweep once with all its reference IDs")
            seen.add(key)
            rows.append(score(scan, pred, ref, args.domain))
    values = pooled(rows) if any(r["labeled"] for r in rows) else None
    print(json.dumps(dict(domain=args.domain, sweeps=rows, pooled=values), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
