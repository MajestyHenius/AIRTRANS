"""Check the local inference bundle against the code version. No network access."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check():
    bad = []
    for line in (ROOT / "model-checksums.txt").read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        file = ROOT / name
        if not file.is_file():
            bad.append(f"Missing {name}")
        elif hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            bad.append(f"Checksum mismatch for {name}")
    if bad:
        raise SystemExit("\n".join(bad) + "\nRestore the models directory from the same source revision.")
    print("All checkpoint and calibration files match this version.")


if __name__ == "__main__":
    check()
