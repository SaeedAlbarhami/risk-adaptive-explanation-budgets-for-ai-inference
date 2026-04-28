#!/usr/bin/env python3
"""Remove all generated data, figures, and calibration files."""
import os

dirs = {
    "data/raw": (".csv",),
    "data/processed": (".csv", ".pkl"),
    "data/calibration": (".json",),
    "data/figures": (".png",),
}

removed = 0
for d, suffixes in dirs.items():
    if not os.path.isdir(d):
        continue
    for name in os.listdir(d):
        if name.endswith(suffixes):
            os.remove(os.path.join(d, name))
            print(f"  rm {d}/{name}")
            removed += 1

print(f"\nRemoved {removed} files.")
