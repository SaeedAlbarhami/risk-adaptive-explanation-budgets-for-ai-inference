#!/usr/bin/env python3
"""Remove all generated data, figures, and calibration files."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

dirs = {
    ROOT / "data/raw": (".csv",),
    ROOT / "data/processed": (".csv", ".pkl"),
    ROOT / "data/calibration": (".json",),
    ROOT / "data/figures": (".png",),
}

removed = 0
for d, suffixes in dirs.items():
    if not d.is_dir():
        continue
    for name in os.listdir(d):
        if name.endswith(suffixes):
            os.remove(d / name)
            print(f"  rm {d.relative_to(ROOT)}/{name}")
            removed += 1

print(f"\nRemoved {removed} files.")
