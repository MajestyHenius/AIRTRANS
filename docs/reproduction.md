# Reproducing AIRTRANS results

[Project overview](../README.md) · [Scores](../results/scores.csv) · [Sweep counts](../results/sweep_counts.csv) · [Timings](../results/timings.csv)

## What can be reproduced here?

| Command from the repository root | Starting point | What it checks |
|:--|:--|:--|
| `python -m airtrans.verify` | Counts, timing observations and checksums | Tables I–III pooled scores, Table IV means, standard deviations, rates and stage totals |
| `python -m airtrans.sbs02` | Archived normalized features, partial labels and fitted heads | The geometry-only and AIRTRANS rows of Table III, including decoding and boundary matches |
| `python -m airtrans.ntu --help` | User-supplied native scan or feature cache | NTU-VIRAL CPU inference |
| `python -m airtrans.graco --help` | User-supplied original firing records or recovered grid | GRACO CPU inference |
| `python -m unittest discover -s tests -v` | Bundled examples and synthetic inputs | Checkpoint loading, reference scoring, point identities and missing support |

The paper tables are tied to the archived observations. The repository provides CPU inference and numerical replay. Repeating sensor acquisition, retraining and timing all third-party methods would require the original datasets, training code and benchmark environment.

### Environment

Use a clean virtual environment. The reference check ran on Windows with Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1 and PyTorch 2.14.0 (CPU). The CSV verification path uses only Python. The SBS02 replay uses NumPy and SciPy. The MAE requires PyTorch.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Run these checks from the repository root.

```bash
python -m pip install -r requirements.txt
python -m airtrans.verify
python -m airtrans.sbs02
python -m unittest discover -s tests -v
```

## Input conventions

### NTU-VIRAL

Use the ground-facing OS1-16 stream from [NTU-VIRAL](https://ntu-aris.github.io/ntu_viral_dataset/). Preserve its native row and column order. Compute ranges in meters before saving. The range matrix uses laser rings and firing columns, so a horizontal rotation, transposition or new angular projection changes the calibrated geometry.

| Profile | Input shape | Unlabeled training sweeps | Readout |
|:--|:--|--:|:--|
| `eee_03` | 16 × 1024 | 200 | SBS02 fold 2 |
| `rtp_02` | 16 × 2048 | 155 | SBS02 fold 2 |
| `sbs_02` | 16 × 1024 | 200 | SBS02 fold 2 for transfer diagnostics |

The NPZ input contains `R` and optionally one distinct integer `point_id` per native cell. If omitted, IDs are row-major cell indices. The frame index selects a deterministic random stream. The archived fit-generator states in [calibration.json](../models/ntu/calibration.json) allow individual recorded frames to be processed out of order. Unlisted frames use the deterministic fallback in [ntu.py](../airtrans/ntu.py).

```bash
python -m airtrans.ntu eee03_1562.npz out_eee03.npz --sequence eee_03 --frame 1562
```

A second input form accepts `features` with shape `(16, M, 2)` and `valid` with shape `(16, M)`. Channels are log10 of the masked reconstruction residual and log10 of normalized range, in that order. This example runs the fixed transfer readout on one of the bundled SBS02 feature files.

```bash
python -m airtrans.ntu results/sbs02/frame_2467.npz prediction.npz
```

Use `python -m airtrans.sbs02` for the four-fold comparison. That command chooses the correct held-out head for each region. The CLI writes a new NPZ with flattened `point_id` and `pred` arrays plus the native `shape`. Choose an unused output filename.

### GRACO

Use the airborne VLP-16 recordings from [GRACO](https://sites.google.com/view/graco-dataset/download). Keep the original firing order, including zero-range records. The raw adapter expects `xyz` shaped `(N, 3)` in meters, `ring` with native firing IDs 0–15, `time` and unique nonnegative `point_id` arrays of length N. The grid adapter also accepts an organized NPZ with `R`, `xyz`, `source_point_id` and `raw_to_slot`. See [the adapter](../airtrans/graco/grid.py).

```bash
python -m airtrans.graco --raw graco03_2314.npz --fraction 0.5892952769037567 --output out_graco.npz
```

The fraction in [sweeps.csv](../models/graco/sweeps.csv) determines the mask seed. It supplies no geometric input. The output includes `point_id`, `pred`, `score` and `input_scope` in source order. The scope flag marks the geometric domain before applying the reference mask.

The GRACO branch fits a 3D support plane and pools context from 64-, 128- and 256-column windows. It uses the masked residual and the inverse hyperbolic sine of signed metric departure. The fitted [readout](../models/graco/old_joint.json) retains its archive name. Its minimum component size is one cell. NTU uses a six-cell minimum. Both use a 0.95 seed threshold and 0.50 growth threshold without azimuth wrap.

## Training and reference splits

- **NTU transfer.** Each sequence uses its own unlabeled MAE. The SBS02 transfer head was fitted on sweeps 1249, 1436, 1530 and 1811, then threshold-calibrated on 2560 and 2935. Earlier weak-reference exploration informed the choice of sequences and readout before the six EEE03 and RTP02 regions were reviewed.
- **SBS02 ablation.** Six candidate foreground sweeps and two controls were reviewed. Each fold uses four regions for fitting, two for validation and two for held-out scoring. The [fold assignments and readouts](../results/sbs02/readouts.json) cover eight regions, 12,142 known points and 14 uncertain points. Each region is scored once per method and seed.
- **GRACO.** The SBS02 MAE was adapted on 200 unlabeled Aerial03-20m sweeps (392–591). Of eight evenly spaced weak-reference sweeps, the first six (783, 1120, 1457, 1795, 2132, 2469) fitted the readout and the last two (2805, 3143) were held out for monitoring. Eight unlabeled GRACO02 sweeps supplied the direction prior. The one-cell minimum was selected after inspecting sparse seeds on sweep 2314 and then held fixed.

### Scoring domains

| Evaluation | Reference | Range | Half-angle |
|:--|:--|:--|--:|
| Table I, NTU | Six human-reviewed regions | (1, 25] m | 45° |
| Table I, GRACO | One human-reviewed deck region | (1, 50] m | 45° |
| Table II, NTU | Sixteen weak-reference sweeps | (1, 25] m | 45° |
| Table II, GRACO | Eight weak-reference sweeps per sequence | (1, 50] m | 45° |
| Table III, SBS02 | Eight human-reviewed regions | (1, 25] m | 60° |

The angle is measured from the nominal ground-facing axis. The 25° fit constraint limits the fitted direction. GRACO readout fitting and inference take plane candidates within 45° and 1–100 m. Self-supervised adaptation uses a 50 m fit limit. A scored point must also be in the declared region and have a known reference label.

Table I uses human-reviewed regional labels. Table II uses a terrain-sheet reference with earlier human corrections on RTP02 and AI-assisted geometric weak references on GRACO. Three RTP02 sweeps occur in both tiers. Keep the tiers separate.

## Scoring and timing

[verify.py](../airtrans/verify.py) pools counts by table, sequence, method and seed. Non-ground is positive. Precision, recall, F1, boundary F1 and IoU are percentages. MCC is dimensionless. The CNN controls average the metrics of seeds 42, 43 and 44 after pooling within each seed. The CSV retains fractional mean FP and FN counts prior to display rounding.

- `U0` and `U1` record ground and foreground abstentions. Both reduce coverage. Only `U1` is added to false negatives for recall, F1 and IoU. Unknown references are excluded before scoring. All reported rows have full coverage on labeled points.
- `refBC` and `predBC` count reference and predicted boundary cells. `hitRef` and `hitPred` count their directional matches. Boundaries use east, south and southeast transitions, a two-cell valid margin and one-cell Euclidean matching. Matching occurs within each sweep before pooling. No reference contour across the pooled domain means unavailable BF1.
- [runtime.csv](../results/runtime.csv) contains stage means and peak allocated GPU memory. [timings.csv](../results/timings.csv) stores the individual end-to-end times. CPU-only memory entries are blank. Values are provided before manuscript display rounding.
- The workstation benchmark used an i7-8700K and RTX 3070 Ti. It timed three passes after three warm-up sweeps. On RTP02, the 10.08 ms core stage is part of 26.57 ms end-to-end. The 16.59 ms at 16 passes in the sensitivity figure comes from a separate ascending-pass profiling run with its own warm-up schedule.

### Numerical checks

The GRACO CPU implementation matched all source IDs and predicted labels on 17 archived evaluation sweeps (491,896 source records). The NTU transfer readout matched the stored predictions for all 395 available feature caches out of 426 scheduled sweeps.

Re-extracting NTU features on CPU changes the random masks relative to CUDA. Across 50 sweeps, the CPU implementation matched the CPU sensitivity extractor. Compared with archived CUDA predictions, 431 of 473,080 emitted cells changed. In the six reviewed NTU regions, all 15,441 evaluated predictions agreed.

These checks describe agreement with archived predictions. Segmentation quality is measured against the references above.
