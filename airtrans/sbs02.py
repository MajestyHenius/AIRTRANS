"""Replay two Table III readouts on archived out-of-fold SBS02 examples."""

import json
import math

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label

from .verify import COUNTS, RESULTS, pooled, read, require

DATA = RESULTS / "sbs02"


def predict(features, valid, head):
    """Use the full native grid for growth before selecting reviewed cells."""
    width = len(head["mean"])
    x = features[valid, -width:].astype(np.float64)
    x = np.clip((x - head["mean"]) / head["std"], -head["clip"], head["clip"])
    logit = np.full(valid.shape, -np.inf)
    logit[valid] = x @ np.asarray(head["coefficient"][0]) + head["intercept"][0]
    regions, n = label(logit >= 0, structure=np.ones((3, 3)))
    keep = np.bincount(regions.ravel(), minlength=n + 1) >= 6
    keep &= np.bincount(regions[logit >= math.log(19)], minlength=n + 1) > 0
    keep[0] = False
    return np.where(valid, keep[regions], -1).astype(np.int8)


def boundary(y, interior):
    contour = np.zeros_like(interior)
    for dy, dx in ((0, 1), (1, 0), (1, 1)):
        part = np.s_[:y.shape[0] - dy, :y.shape[1] - dx]
        contour[part] |= y[part] != y[dy:, dx:]
    return contour & interior


def counts(pred, ref):
    known = ref >= 0
    require(np.all(pred[known] >= 0), "Unexpected rejection in reviewed region")
    cm = np.bincount(2 * ref[known] + pred[known], minlength=4)
    interior = binary_erosion(known, structure=np.ones((5, 5)))
    g, p = boundary(ref, interior), boundary(pred, interior)
    # One cell in Euclidean distance: the center and its four axial neighbors.
    vals = [*cm, 0, 0, g.sum(), p.sum(), (p & binary_dilation(g)).sum(),
            (g & binary_dilation(p)).sum()]
    return dict(zip(COUNTS, map(int, vals)))


def replay():
    cfg = json.loads((DATA / "readouts.json").read_text(encoding="utf-8"))
    records = {(x["method"], int(x["sweep"])): x for x in read("sweep_counts.csv")
               if x["table"] == "III"}
    for method, heads in cfg["models"].items():
        rows, seen = [], set()
        for split in cfg["splits"]:
            head = heads[split["fold"]]
            require(head["fold"] == split["fold"], split)
            for frame in split["check_frames"]:
                require(frame not in seen and frame not in split["train_frames"]
                        and frame not in split["validation_frames"], frame)
                seen.add(frame)
                with np.load(DATA / f"frame_{frame}.npz", allow_pickle=False) as data:
                    pred = predict(data["features"], data["valid"], head)
                    row = counts(pred.ravel()[data["region_id"]], data["reference"])
                expected = records[method, frame]
                require(all(row[k] == int(expected[k]) for k in COUNTS), (method, frame))
                rows.append(row)
        require(len(seen) == 8, seen)
        yield method, pooled(rows)


if __name__ == "__main__":
    for method, scores in replay():
        print(f"{method}: F1 {scores['F1']:.2f}% | FP {scores['FP']} | FN {scores['FN']}")
