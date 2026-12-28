# AIRTRANS

**Separate ground and foreground in one airborne LiDAR sweep.**

AIRTRANS takes one revolution of a ground-facing spinning LiDAR and returns one prediction per source record. A road, slope or bridge deck can be the supporting surface. A car, tree or railing above it is foreground.

[Choose a recording](docs/input.md) · [Run inference](#run-one-sweep) · [Score your labels](docs/evaluation.md) · [Manuscript protocol](docs/protocol.md)

## Will my scan work?

Start with the acquisition geometry. The sensor must see enough of the supporting surface to fit a reference. Each measurement must retain its position in the firing sequence. The two adapters implement different ways of recovering the same **ring × firing-column** grid.

| Your recording | Input path | Reference configuration |
|---|---|---|
| Organized, ground-facing OS1-16 with a nearly horizontal spin axis | Preserve the 16 native rows and the original column phase | [NTU-VIRAL](https://ntu-aris.github.io/ntu_viral_dataset/) |
| Obliquely mounted VLP-16 with original firing IDs, times and empty returns | Recover firing cycles and retain the source index of each return | [GRACO aerial](https://sites.google.com/view/graco-dataset/download) |

The four trained checkpoints and their calibration parameters come with the code. You supply the recordings. Inference requires neither labels nor per-sweep IMU or altitude measurements. For a new sensor or mount, check the [compatibility guide](docs/input.md#other-recordings) before reusing a checkpoint.

## Setup

Use Python 3.11 from the project root. Create an environment with `python -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on Linux and macOS.

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-bag.txt
```

The second command is needed only for ROS bag conversion. The reference implementation runs on CPU.

Check the bundled parameters and run the offline tests before inference.

```bash
python -m airtrans.check
python -m unittest discover -s tests -v
```

The [model manifest](model-checksums.txt) covers all four checkpoints and the fitted parameters. The tools read local files and make no network requests.

## Run one sweep

Choose the workflow for your sensor. For a first run, the examples read the middle sweep of a local recording using its message count alone. Replace the path with your own file and match the model profile to your acquisition. Use `--frame N` in place of `--middle` to select **any zero-based position on the LiDAR topic**.

### Organized OS1-16

```bash
python -m airtrans.prepare ntu data/eee_03.bag runs/scan.npz --middle
python -m airtrans.ntu runs/scan.npz runs/labels.npz --sequence eee_03
python -m airtrans.cloud runs/scan.npz runs/labels.npz runs/cloud.ply
```

### Oblique VLP-16

```bash
python -m airtrans.prepare graco data/aerial-03-20m.bag runs/flight.npz --middle
python -m airtrans.graco --raw runs/flight.npz --output runs/flight_labels.npz
python -m airtrans.cloud runs/flight.npz runs/flight_labels.npz runs/flight.ply
```

Open the PLY in a point-cloud viewer. Blue marks ground, orange marks foreground and gray marks observed returns without a prediction. The viewer export omits empty records. The prediction NPZ keeps every original ID, including empty records.

```python
import numpy as np

with np.load("runs/labels.npz") as result:
    ids, labels = result["point_id"], result["pred"]
    foreground_ids = ids[labels == 1]
    ground_ids = ids[labels == 0]
    unclassified_ids = ids[labels == -1]
```

Choose fresh output paths for each run. To work from arrays or reuse a model across sweeps, see [input formats and Python examples](docs/input.md).

## How it works

1. Estimate the supporting surface from the sweep and normalize each range by its expected distance along the viewing ray.
2. A frozen ViT-MAE reconstructs masked patch columns over 16 passes. The residual describes how well each return fits its spatial context.
3. A fitted linear readout combines the residual and geometric departure. Region growing yields the labels, which are mapped back to source IDs.

The MAE learns from unlabeled sweeps. The readout uses limited supervision. Inference uses one sweep at a time.

## Evaluation

With your own reference labels, [evaluate a sequence](docs/evaluation.md) using precision, recall, F1, MCC, boundary F1 and foreground IoU. The evaluator pools counts across sweeps and reports abstentions. [Experiment design](docs/protocol.md) explains the recording choices, training splits and evaluation masks.

**Manuscript**

*AIRTRANS: Directional Range Normalization and Masked Reconstruction for Single-Sweep Airborne LiDAR Ground Separation.*

Record the code revision, model checksums, recording version and sweep indices with your experiment.
