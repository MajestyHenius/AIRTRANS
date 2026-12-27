"""Run the GRACO CPU reference on one native VLP-16 sweep."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import organize, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--grid", type=Path, help="NPZ with R, xyz, source_point_id, raw_to_slot")
    src.add_argument("--raw", type=Path, help="NPZ with xyz, ring, time, point_id in firing order")
    parser.add_argument("--fraction", type=float, required=True, help="Sweep fraction for mask seeding")
    parser.add_argument("--output", type=Path, required=True, help="New output NPZ path")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("--output must be a new .npz file")
    with np.load(args.raw or args.grid, allow_pickle=False) as sweep:
        output, info = predict(organize(sweep) if args.raw else sweep, args.fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **output)
    info["emitted"] = int((output["pred"] >= 0).sum())
    info["abstained"] = int((output["pred"] < 0).sum())
    print(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()
