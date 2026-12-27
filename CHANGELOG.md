# Version history

## v1.0.0-rc.1

First paper-aligned review candidate.

- Provides CPU inference for NTU-VIRAL and GRACO with four frozen ViT-MAE checkpoints.
- Includes the fitted SBS02 transfer readout and GRACO metric-departure readout.
- Replays the SBS02 geometry and joint ablations on eight held-out regions across four folds.
- Recomputes Tables I–III from sweep counts and validates Table IV summaries against 720 timing observations.
- Tracks model and result files in [SHA256SUMS](SHA256SUMS).

## Version policy

Each tagged snapshot keeps its code, checkpoints, protocol and results together. A change to the assessed regions, supervision, readout or model weights receives a new version and a description of its effect on the results. Release candidates carry the `rc` suffix until author review is complete.
