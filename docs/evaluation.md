# Scoring a sequence

[Overview](../README.md) · [Preparing scans](input.md) · [Experiment design](protocol.md)

## Supply a reference

Run inference first. For accuracy evaluation, provide one local NPZ per sweep with `point_id` and `label` arrays. IDs match the original PointCloud2 record indices or the unique IDs you supplied in the scan. Use `0` for the local supporting surface, `1` for structures rising above it and `-1` for unknown. Missing reference IDs also count as unknown.

A bridge deck can serve as the supporting surface even when another surface lies below it. Mark a railing above the deck as foreground. Leave ambiguous returns unknown. Keep manually reviewed labels and automatically generated references in separate runs.

To save your independently reviewed labels, use the IDs exported by `airtrans.prepare`. For example, given annotated IDs and their labels for a sweep:

```python
import numpy as np

with np.load("runs/scan.npz") as scan:
    np.savez_compressed("runs/reference.npz",
                        point_id=np.asarray(reviewed_ids, dtype=np.int64),
                        label=np.asarray(reviewed_labels, dtype=np.int8),
                        frame=scan["frame"], message_time_ns=scan["message_time_ns"])
```

Retain the frame and timestamp to catch mismatched files. A point ID is unique within a sweep. If timestamps are absent, confirm that the reference, scan and prediction come from the same recording and sweep.

## Run

```bash
python -m airtrans.evaluate ntu --case runs/scan.npz runs/labels.npz runs/reference.npz
```

For multiple sweeps, repeat `--case` in the same invocation. Use one sequence, method and reference type per run. Combine all regions of a sweep into one reference, assigning at most one label to each source ID.

```bash
python -m airtrans.evaluate graco --case runs/a.npz runs/a_pred.npz runs/a_ref.npz --case runs/b.npz runs/b_pred.npz runs/b_ref.npz
```

To score another method, save its original IDs in `point_id` and predictions in `pred`. Include every record and set `pred=-1` wherever the method produces no label. Use the same scans and references. The evaluator joins by ID and rejects duplicate, missing or foreign prediction IDs.

## Which points count?

The command applies a geometric mask, then keeps the known reference labels inside it. Inference runs on the complete input before this scoring mask is applied.

| Argument | Ground-facing half-angle | Sensor range |
|---|---:|---:|
| `ntu` | 45° about sensor +y | 1 < R ≤ 25 m |
| `graco` | 45° about the fixed GRACO direction prior | 1 < R ≤ 50 m |
| `sbs02` | 60° about sensor +y | 1 < R ≤ 25 m |

The half-angle measures ray direction relative to the nominal ground-facing axis. The installation pitch and the 25° constraint on reference fitting have different roles. The `sbs02` option selects a scoring mask only. It does not train or cross-validate the readout.

## Read the output

The command prints JSON. Each sweep records the number of returns in the cone, those without a known reference, the labeled count, confusion counts, abstentions and boundary counts. A local reference typically leaves much of the cone unlabeled.

- Foreground is positive. The evaluator sums counts within the sequence before computing metrics.
- Both ground abstentions (`U0`) and foreground abstentions (`U1`) reduce coverage. Foreground abstentions also enter the effective false-negative count for recall, F1 and IoU.
- Boundary matching uses the native grid with east, south and southeast transitions, a two-cell valid margin and one-cell Euclidean tolerance. Matches are counted within each sweep. Spurious boundaries on a sweep without reference contours remain in the pooled prediction count.
- Precision, recall, F1, boundary F1 and foreground IoU are percentages. MCC ranges from −1 to 1. Coverage is a fraction. Higher values are better for all six metrics.
- MCC and boundary F1 require both reference classes and full output coverage. A constant prediction gives MCC zero under these conditions. Boundary F1 also requires reference contours. Undefined metrics are `null`. If no sweep has labeled support, the entire pooled result is `null`.

The model never reads the evaluation reference. Comparing your scores with manuscript values requires the same fitted parameters, scoring scope and reference labels.
