"""Run the GRACO CPU reference on one native VLP-16 sweep."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import MODEL_DIR, organize, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--grid", type=Path, help="NPZ with R, xyz, source_point_id, raw_to_slot")
    src.add_argument("--raw", type=Path, help="NPZ with xyz, ring, time, point_id in firing order")
    parser.add_argument("--fraction", type=float, help="Mask seed fraction if absent from the input")
    parser.add_argument("--output", type=Path, required=True, help="New output NPZ path")
    args = parser.parse_args()
    if not (MODEL_DIR / "runtime.json").is_file():
        parser.error("Missing GRACO parameters. Check your copy with python -m airtrans.check")
    torch.set_num_threads(4)
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("--output must be a new .npz file")
    with np.load(args.raw or args.grid, allow_pickle=False) as sweep:
        fraction = float(sweep["fraction"].item()) if "fraction" in sweep else args.fraction
        if fraction is None or not 0 <= fraction <= 1:
            parser.error("Supply --fraction in [0, 1] or use airtrans.prepare")
        if args.fraction is not None and fraction != args.fraction:
            parser.error("--fraction conflicts with the stored fraction")
        output, info = predict(organize(sweep) if args.raw else sweep, fraction)
        for key in ("frame", "message_time_ns"):
            if key in sweep:
                output[key] = sweep[key]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **output)
    info["emitted"] = int((output["pred"] >= 0).sum())
    info["abstained"] = int((output["pred"] < 0).sum())
    print(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()
