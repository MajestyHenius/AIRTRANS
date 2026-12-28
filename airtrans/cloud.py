"""Write a colored sensor-frame PLY from a prepared sweep and predictions."""

import argparse
from pathlib import Path

import numpy as np

from .records import aligned


def write_cloud(scan, prediction, path):
    pred = aligned(scan, prediction, "pred")
    xyz = scan["xyz"].reshape(len(pred), 3)
    observed = np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 0)
    rgb = np.array([[153, 156, 167], [38, 135, 172], [243, 133, 52]], np.uint8)
    vertices = np.empty(int(observed.sum()), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    vertices["xyz"] = xyz[observed]
    vertices["rgb"] = rgb[1 + pred[observed]]
    header = f"""ply
format binary_little_endian 1.0
element vertex {len(vertices)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
    with path.open("xb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertices.tobytes())
    print(f"{len(vertices)} visible returns | {np.sum(~observed)} empty or invalid records")
    print(f"Ground {np.sum(pred[observed] == 0)} | foreground {np.sum(pred[observed] == 1)}"
          f" | unclassified {np.sum(pred[observed] == -1)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".ply" or args.output.exists():
        parser.error("Choose an unused output .ply path")
    with np.load(args.sweep, allow_pickle=False) as scan, np.load(args.prediction, allow_pickle=False) as pred:
        if "xyz" not in scan or "point_id" not in scan:
            parser.error("Use the output of airtrans.prepare, including xyz and point_id")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_cloud(scan, pred, args.output)


if __name__ == "__main__":
    main()
