# How the manuscript experiments were designed

[Overview](../README.md) · [Input guide](input.md) · [Scoring](evaluation.md)

## Why these recordings?

The task is to separate the local supporting surface from foreground in one airborne sweep. Even on a flat surface, range grows as a beam points farther from the surface normal. AIRTRANS estimates that directional trend and uses masked reconstruction to measure the remaining spatial regularity. The native grid keeps adjacent firings together and maps predictions back to the original returns.

NTU-VIRAL and GRACO both retain that structure. They expose the method to two mounting geometries.

- **NTU-VIRAL.** The ground-facing OS1-16 rotates about a nearly horizontal axis. A separable cosine fit estimates expected ranges. The readout combines a log range ratio with the masked reconstruction residual.
- **GRACO.** The aerial VLP-16 has a 45° mounting pitch. The reference uses a 3D ray–plane fit and a metric departure term to accommodate varying flight altitude. Sparse inference combines 64-, 128- and 256-column contexts.

The profiles name the calibrations used for these experiments. Their sequence IDs do not define the task. The method relies on visible support. In enclosed spaces a wall or ceiling may dominate the fit. Such failures belong in a coverage audit.

## Training and transfer

The ViT-MAE learns on unlabeled sweeps. Each normalized 16 × 64 window forms 4 × 4 patches. Half the patch columns are masked across all rings. At inference, 16 masked passes use the frozen encoder and decoder. A three-parameter logistic readout combines the residual with geometric departure.

**NTU-VIRAL.** Each sequence has a separate MAE. Unlabeled training used sweeps 746–945 on SBS02, 1008–1207 on EEE03 and 831–985 on RTP02. Eight reviewed SBS02 regions comprised six foreground-containing sweeps and two ground controls. The four chronological blocks were (1249, 1436), (1530, 1811), (2279, 2467) and (2560, 2935).

The four-fold ablation rotates the held-out block. The transfer configuration uses the fold-2 readout fitted on the first two blocks and calibrated on the last block. Weak-reference exploration fixed that readout before annotation of the EEE03 and RTP02 target regions. Running the fixed model on SBS02 is a transfer diagnostic. The four-fold experiment requires separate readouts and held-out references.

**GRACO.** Starting from SBS02, the MAE was adapted on unlabeled Aerial03-20m sweeps 392–591. Eight unlabeled Aerial02-20m sweeps supplied a fixed sensor-frame direction prior. The first six uniformly scheduled weak-reference sweeps on Aerial03 (783, 1120, 1457, 1795, 2132 and 2469) fitted the readout. The last two (2805 and 3143) were held out for monitoring. A one-cell minimum component size was fixed for GRACO after inspecting sparse seeds on sweep 2314.

### Processing order

The NTU fit originally drew hypotheses from a sequential random stream. The calibration file stores the generator state at the start of each scheduled EEE03 and RTP02 sweep so that individual sweeps can be rerun in any order. Other indices use a deterministic seed derived from the frame number. All sweeps fit the reference from the supplied ranges. The index also seeds the NTU masking passes.

## Reference selection

**Reviewed regions.** Earlier exploration informed the choice of the EEE03 courtyard and RTP02 sloped road. The planned schedules are `range(1458, 1661, 8)` and `range(2901, 3023, 8)` in Python. For each schedule of length `n`, the three review positions were `n//4`, `n//2` and `3*n//4`. This gives EEE03 sweeps 1506, 1562 and 1610, and RTP02 sweeps 2933, 2965 and 2997. GRACO uses a reviewed bridge-deck region on Aerial03 sweep 2314. Reviewed regions cover only part of a sweep.

**Multi-sweep weak references.** The RTP02 schedule contains 16 sweeps, including the three reviewed frame indices. The weak references are terrain-sheet estimates with earlier human corrections. GRACO uses AI-assisted geometric references on Aerial01-40m and Aerial03-20m. Each sequence uses pairs of sweeps starting at `floor(f * (N - 1))` and ten sweeps later, for `f` in 0.33, 0.50, 0.67 and 0.84 and `N` messages on the LiDAR topic. Score these references separately from reviewed regions.

## What you can reproduce

| Goal | Required inputs |
|---|---|
| Produce labels and a colored cloud | Compatible recording and matching model parameters |
| Evaluate a method on your own regions | Above plus independent reference labels keyed by point ID |
| Match a manuscript accuracy row exactly | The original regions, label decisions, scoring mask, model state and inference conditions |
| Repeat the four-fold ablation or GPU timings | Additional fold-specific training, feature and benchmark artifacts |

This source package provides conversion, CPU inference, visualization export and scoring. Recordings, annotations, cached residuals, predictions and result tables are excluded. The public recordings supply sensor measurements. The review decisions and weak labels are author-created. CPU and GPU random mask streams can differ. For a repeatable comparison, record the device, package versions, source revision, checkpoint hashes, input frame and mask seed.
