# GRACO single-sweep inference

Run from the repository root with NumPy, SciPy and PyTorch installed. The CPU reference uses the adapted MAE and the two-feature readout in [models/graco](../../models/graco). It evaluates 16 masks serially per window. Table IV reports a separate batched GPU benchmark.

## Input

Export a GRACO aerial VLP-16 sweep as an NPZ with these arrays. Preserve the original message order, including zero-range records. Do not sort by ring or transform coordinates into a world frame.

| Field | Shape | Meaning |
| --- | --- | --- |
| `xyz` | N × 3 | Sensor-frame coordinates in meters, float32 |
| `ring` | N | Original GRACO PointCloud2 firing ID, integer 0–15 |
| `time` | N | Per-return firing time from the message |
| `point_id` | N | Unique nonnegative integer, e.g. the original record index |

For example, with sweep 2314 from aerial-03-20m saved locally as `sweep.npz`:

```sh
python -m airtrans.graco --raw sweep.npz --fraction 0.5892952769037567 --output prediction.npz
```

Use [sweeps.csv](../../models/graco/sweeps.csv) to reproduce the mask seeds for the paper sweeps. The fraction is used only in `10000 + int(100 * fraction)`, the base seed for per-window masking. For a new sweep choose a reproducible value in [0, 1].

Alternatively, replace `--raw sweep.npz` with `--grid grid.npz` for an already organized grid. The arrays are `R[16,W]`, `xyz[16*W,3]`, `source_point_id[16*W]`, and `raw_to_slot[N]`. The last array maps each original record to its flat row-major cell. Rows are ordered by elevation, columns by firing cycle, and width is padded to a multiple of 64. Unoccupied cells use NaN coordinates and ranges and ID −1. Zero-range source records retain their IDs.

## Output

The output NPZ contains `point_id`, `pred` (−1 for no output, 0 for ground, 1 for foreground), `score` (foreground probability before region growing), and `input_scope`, all in source order. The CLI prints fit diagnostics. Insufficient support produces an unavailable status and preserves IDs.

Plane fitting uses a 45° cone with 1 < range < 100 m. The evaluation mask `input_scope` uses the same cone with 1 < range ≤ 50 m. To score a region, also apply its known-reference mask by point ID. The geometric mask alone does not identify the reviewed subset.

## Local verification

The 17 sweeps in the evaluation schedule yielded 491,896 original records, including zero-range placeholders. Across these sweeps the reconstructed grids, output IDs, evaluation masks and discrete predictions matched the archived CPU results. The input sweeps are not bundled.
