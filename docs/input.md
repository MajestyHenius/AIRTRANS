# Preparing your own scans

[Overview](../README.md) · [Evaluation](evaluation.md) · [Experiment design](protocol.md)

## Decide what to collect

One input is a complete turn of a rotating 16-beam airborne scanner. A usable scan has a visible local supporting surface and a recoverable measurement order. Geometry can change across the sweep. Retain the native beam direction, missing returns and original record identity before filtering or registration.

For an inference trial, choose a recording and a sweep index from its acquisition metadata. To compare methods, define an interval, sample schedule and scoring region before inspecting predictions. Include sweeps where a method cannot fit a surface. Record the reason for any acquisition failure.

## Starting from a ROS1 bag

Obtain a bag from the dataset owner or use your own compatible recording. Keep the raw file outside version control. Use `python -m airtrans.prepare --help` for the command syntax. The extractor reads a local file and writes a single NPZ.

| Layout | Default PointCloud2 topic | Required organization |
|---|---|---|
| `ntu` | `/os1_cloud_node2/points` | 16 rows, 1024 or 2048 columns, row index equal to `ring` |
| `graco` | `/velodyne/points` | One original record stream with height 1 and variable width |

Use `--middle` to test the data path at index `N // 2`, where `N` counts messages on the selected topic. The midpoint is a convenience for the first run and carries no assumption of favorable terrain. For an explicit sweep, replace it with `--frame N` for any valid zero-based index.

The index counts messages on that topic in bag time order, starting at zero. ROS `header.seq` and indices over the whole bag can differ. Use `--topic` only to change the topic name for the same binary layout. The reader expects little-endian PointCloud2 with no extra padding between rows. It reads field offsets from each message. Each exported sweep retains its frame index and bag timestamp.

### NTU-VIRAL

From the [official sequence list](https://ntu-aris.github.io/ntu_viral_dataset/), obtain and unpack the ROS bag for the profile you want to run. Use the ground-facing scanner. The horizontal navigation scanner observes a different scene geometry.

| `--sequence` | Native shape | Nominal ground-facing column (zero-based) |
|---|---|---:|
| `eee_03` | 16 × 1024 | 266 |
| `rtp_02` | 16 × 2048 | 524 |
| `sbs_02` | 16 × 1024 | 271 |

The sequence option loads the corresponding MAE, column phase, fit interval and normalization. All three use the same fixed transfer readout. The model uses the measured scan to estimate the supporting surface. The reference extractor reads float32 sensor-frame `x, y, z` in meters and uint8 `ring`. It computes `R = norm(xyz)` at each native cell. Keep row and column order unchanged. Reprojection, destaggering or using a different range field can change the input seen by the model.

If you already have organized XYZ, prepare the following arrays yourself. Here `xyz_grid` has shape `(16, M, 3)` and `frame_index` is the nonnegative sweep number.

```python
import numpy as np

xyz = np.asarray(xyz_grid, dtype=np.float32)
R = np.linalg.norm(xyz, axis=2)
np.savez_compressed("scan.npz", R=R, frame=frame_index,
                    xyz=xyz.reshape(-1, 3), point_id=np.arange(R.size))
```

Inference needs `R` and a frame number stored in the file or passed via `--frame`. If IDs are omitted, `row * M + column` is used. Provide a unique integer per cell if using other IDs. Keep XYZ and IDs for the PLY writer and the scoring command. Zero returns remain in place.

To process a sequence in Python, load the matching model once. Each item in `sweeps` supplies the frame number and the native range matrix in meters.

```python
from airtrans import ntu

profile = "eee_03"
model = ntu.load_model(profile)
for frame_index, R in sweeps:
    labels = ntu.predict_range(R, profile, frame_index, model)
    print(frame_index, labels.shape, (labels == 1).sum())
```

### GRACO

Choose the aerial LiDAR bag from the [official GRACO recordings](https://sites.google.com/view/graco-dataset/download). The reference uses the pitched VLP-16. The adapter restores columns at firing-ID wraparound, maps alternating laser banks to rows and pads to a multiple of 64 columns. It retains each source record, including zero-range placeholders.

For a direct NPZ input, save the following arrays in original message order.

| Array | Type and shape | Meaning |
|---|---|---|
| `xyz` | float32 `(N, 3)` | Sensor-frame coordinates in meters |
| `ring` | uint16 `(N,)` | Original firing ID from 0 to 15 |
| `time` | float32 `(N,)` | Per-return time from the message |
| `point_id` | int64 `(N,)` | Distinct nonnegative source IDs |
| `fraction` | scalar | Fraction of the bag duration at this message |

An incomplete first firing cycle and negative relative times can occur. Preserve the original ordering even when the time field decreases. Reshaping every 16 records into a column can silently move points to the wrong rays.

The fixed GRACO checkpoint was adapted on Aerial03. The same parameters are used for Aerial01.

The converter computes `fraction = (message_time_ns - start_ns) / (end_ns - start_ns)` over the whole bag. This sets the mask seed via `10000 + int(100 * fraction)`. For a new standalone sweep without a bag time base, use a documented value between 0 and 1 via `--fraction`. Use the same value across repeat runs.

```python
import numpy as np
from airtrans import graco

model = graco.load_model()
with np.load("runs/flight.npz") as raw:
    grid = graco.organize(raw)
    result, fit = graco.predict(grid, float(raw["fraction"]), model)
    assert np.array_equal(result["point_id"], raw["point_id"])
    print(fit["status"])
```

`score` is the foreground probability before region growing. Use `pred` for final segmentation. `input_scope` identifies the geometric scoring cone before applying any reference mask.

## Other recordings

Check mounting direction, row order, firing phase, angular sampling and the amount of visible support. A registered map or unordered XYZ-only cloud usually lacks the firing history required by these adapters. A 16-row array alone cannot identify the sensor geometry.

A changed mount requires a compatible direction prior or phase. A different scan distribution may also require new range statistics, MAE adaptation and readout calibration on separate development data. The supplied inference paths use fixed profiles. Training code is outside this preview.

If the entire output is `-1`, first inspect the topic, units, missing returns and ground-facing direction. Then check whether the support is dominated by a wall, canopy or ceiling. Keep the failed sweep in any evaluation schedule.
