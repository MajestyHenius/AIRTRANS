"""Recompute the published summaries from sweep counts and timing observations."""

import csv
import hashlib
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COUNTS = "TN FP FN TP U0 U1 refBC predBC hitPred hitRef".split()
METRICS = "Precision Recall F1 MCC BF1 IoU FP FN".split()


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_files():
    paths = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(ROOT in path.parents and name not in paths, name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)
        paths.add(name)
    require(all(str(p.relative_to(ROOT).as_posix()) in paths
                for p in RESULTS.rglob("*") if p.is_file()), "Unlisted result file")
    return len(paths)


def pooled(rows):
    """Pool confusion and matched contour counts before taking ratios."""
    tn, fp, fn, tp, u0, u1, ref, pred, mp, mr = [
        sum(int(row[k]) for row in rows) for k in COUNTS
    ]
    n = tn + fp + fn + tp + u0 + u1
    require(n > 0 and 0 <= mp <= pred and 0 <= mr <= ref, "Invalid counts")
    full = u0 + u1 == 0
    fn_eff = fn + u1
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = bf1 = None
    if full and (tp + fn) and (tn + fp):
        mcc = (tp * tn - fp * fn) / denom if denom else 0.0
    if full and ref:
        bf1 = 200 * mp * mr / (mp * ref + mr * pred) if mp * mr else 0.0

    def pct(num, den):
        return 100 * num / den if den else None

    return dict(Precision=pct(tp, tp + fp), Recall=pct(tp, tp + fn_eff),
                F1=pct(2 * tp, 2 * tp + fp + fn_eff), MCC=mcc, BF1=bf1,
                IoU=pct(tp, tp + fp + fn_eff), FP=fp, FN=fn,
                coverage=1 - (u0 + u1) / n)


def check_scores():
    runs = defaultdict(lambda: defaultdict(list))
    scopes = {}
    for row in read("sweep_counts.csv"):
        key = (row["table"], row["sequence"], row["method"])
        point_counts = [int(row[k]) for k in COUNTS]
        require(min(point_counts) >= 0, key)
        tn, fp, fn, tp, u0, u1, ref = point_counts[:7]
        scope = (tn + fp + u0, tp + fn + u1, int(row["unknown"]), ref)
        cell = (*key[:2], row["sweep"])
        require(scopes.setdefault(cell, scope) == scope, cell)
        runs[key][row["seed"]].append(row)
    expected = read("scores.csv")
    require(len(runs) == len(expected) == 63, "Table size")
    schedules = {}
    for row in expected:
        key = (row["table"], row["sequence"], row["method"])
        seeds = runs.pop(key)
        require(set(seeds) == ({"42", "43", "44"} if key[2].startswith("CNN") else {""}), key)
        results = []
        for frames in seeds.values():
            sweeps = {f["sweep"] for f in frames}
            require(len(frames) == len(sweeps) and
                    schedules.setdefault(key[:2], sweeps) == sweeps, key)
            result = pooled(frames)
            require(result["coverage"] == 1, key)
            results.append(result)
        for k in METRICS:
            value = statistics.mean(r[k] for r in results)
            require(math.isclose(value, float(row[k]), abs_tol=1e-9), (key, k, value))
    return len(expected)


def check_runtime():
    groups = defaultdict(list)
    for x in read("timings.csv"):
        groups[x["sequence"], x["method"]].append(float(x["total_ms"]))
    expected = read("runtime.csv")
    require(len(groups) == len(expected) == 20, "Runtime table size")
    n = 0
    for x in expected:
        obs = groups.pop((x["sequence"], x["method"]))
        n += len(obs)
        require(len(obs) == int(x["n"]), x)
        # Archived sweep totals have four decimal places in milliseconds.
        for key, value in [("mean_ms", statistics.mean(obs)), ("sd_ms", statistics.stdev(obs))]:
            require(abs(float(x[key]) - value) < 0.00006, (x, key))
        mean = float(x["mean_ms"])
        require(abs(1000 / mean - float(x["hz"])) < 1e-8, x)
        parts = sum(float(x[k]) for k in ["prep_ms", "core_ms", "post_ms"])
        require(abs(parts - mean) < 1e-4, x)
    require(n == 720, n)
    return n


def main():
    print(f"SHA-256 verified for {check_files()} files.")
    print(f"Tables I-III: {check_scores()} rows matched.")
    print(f"Table IV: {check_runtime()} timed sweeps checked.")


if __name__ == "__main__":
    main()
