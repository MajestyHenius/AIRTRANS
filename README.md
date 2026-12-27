# AIRTRANS

**Directional Range Normalization and Masked Reconstruction for Single-Sweep Airborne LiDAR Ground Separation**

[Quick start](#quick-start) · [Inference](#run-a-sweep) · [Evaluation protocol](docs/reproduction.md) · [All results](results/scores.csv) · [Version history](CHANGELOG.md)

AIRTRANS separates the local supporting surface from foreground structures in one revolution of an airborne spinning LiDAR. It operates on the native **ring × firing-column** matrix and returns a label for each source record. Inference uses the scan itself, with no per-sweep IMU leveling, external flight height or multi-sweep registration.

![The same NTU-VIRAL sweep shown as a point cloud, raw range, normalized range, reconstruction residual and predicted labels. The lower panel illustrates column masking during training and inference.](docs/airtrans.png)

*NTU-VIRAL EEE03, sweep 1562. Both clouds use the same sensor-frame plan view. The center panels retain their native scan coordinates. The crop illustrates the pipeline.*

## How it works

1. **Normalize the viewing geometry.** Fit a support surface to the observed returns and divide each measured range by its expected slant range on that surface.
2. **Learn spatial context.** Train a compact ViT-MAE on unlabeled scans by masking entire patch columns across all rings. At inference, the frozen encoder and decoder reconstruct the masked cells over 16 passes.
3. **Separate ground and foreground.** A three-parameter logistic readout combines the reconstruction residual with geometric departure. Seeded region growth connects foreground cells before labels are mapped back to point IDs.

The MAE is self-supervised. The readout uses limited supervision. A road, slope or bridge deck can serve as the local ground surface.

## Quick start

From the repository root, check the file hashes and recompute the paper summaries with Python 3.11. This first check uses only the standard library.

```bash
python -m airtrans.verify
```

To replay the four-fold SBS02 experiment on CPU, install the dependencies in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m airtrans.sbs02
```

```text
Geometry only: F1 91.72% | FP 9 | FN 15
AIRTRANS: F1 92.36% | FP 7 | FN 15
```

This replay starts from archived normalized geometry and MAE features. It runs the held-out readouts, region growth, and point and boundary scoring on eight reviewed regions. No dataset download is needed.

## Results on human-reviewed regions

Scores are pooled within each sequence. Non-ground is the positive class. All six metrics are higher-is-better. MCC is on a scale from −1 to 1. The other metrics are percentages.

| Dataset | Sequence | Reviewed points | Precision | Recall | F1 | MCC | Boundary F1 | IoU |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| NTU-VIRAL | EEE03 | 2,129 | 96.86 | 99.35 | 98.09 | 0.9795 | 100.00 | 96.25 |
| NTU-VIRAL | RTP02 | 13,312 | 77.93 | 95.32 | 85.75 | 0.8577 | 92.40 | 75.05 |
| GRACO | Aerial03-20m | 959 | 100.00 | 71.69 | 83.51 | 0.7912 | 75.59 | 71.69 |

On the undulating RTP02 regions, AIRTRANS achieved 85.75% F1 against 75.54% for TerraSeg-S. On the elevated GRACO bridge deck, it preserved all 634 ground returns and missed 92 of 325 foreground returns.

[Tables I–III](results/scores.csv) include the eight comparators, the separate multi-sweep weak-reference evaluation and the SBS02 ablations. [Table IV](results/runtime.csv) records the workstation benchmark. [Reproduction notes](docs/reproduction.md) describe exactly which inputs each comparison uses.

## Run a sweep

The CPU implementations include three NTU-VIRAL checkpoints and one adapted GRACO checkpoint. For your own data, prepare one sweep as an NPZ file following the [input conventions](docs/reproduction.md#input-conventions).

```bash
python -m airtrans.ntu eee03_1562.npz prediction_ntu.npz --sequence eee_03 --frame 1562
python -m airtrans.graco --raw graco03_2314.npz --fraction 0.5892952769037567 --output prediction_graco.npz
```

The output arrays `point_id` and `pred` pair each source record with its prediction. Labels are `0` for ground, `1` for foreground and `-1` for abstention.

## Repository guide

| Path | Contents |
|:--|:--|
| [airtrans/](airtrans/) | Shared ViT-MAE, sensor-specific inference, replay and verification |
| [models/](models/) | Checkpoints, normalization parameters, fitted readouts and scan profiles |
| [results/](results/) | Sweep-level counts, timing samples, aggregate tables and SBS02 replay inputs |
| [docs/reproduction.md](docs/reproduction.md) | Data access, splits, scoring conventions and runtime protocol |
| [tests/](tests/) | Offline checks for inference, point IDs, abstentions and paper results |

The release focuses on inference and evaluation. Original flight recordings are available from [NTU-VIRAL](https://ntu-aris.github.io/ntu_viral_dataset/) and [GRACO](https://sites.google.com/view/graco-dataset/download). Training pipelines and third-party baseline implementations are outside this release.

## Citing the work

*AIRTRANS: Directional Range Normalization and Masked Reconstruction for Single-Sweep Airborne LiDAR Ground Separation.* Research manuscript. Please record the Git tag or commit used for your experiment.
