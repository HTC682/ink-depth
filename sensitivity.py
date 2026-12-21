"""Check whether the AP comparison depends on a particular ink coverage cutoff."""

from pathlib import Path

import numpy as np

from depth import precision_metrics

if __name__ == "__main__":
    print("surface   votes    positive   shifted    mixed    delta AP")
    for name in ("0841", "0009b"):
        with np.load(Path("scores") / f"{name}.npz") as data:
            count, left, right = (data[key] for key in ("votes", "shift", "mixed"))
        for minimum in (1, 4, 8, 9, 12, 16):
            y = count >= minimum
            a, b = (precision_metrics(y, p)[0] for p in (left, right))
            print(
                f"{name:7} {minimum:7} {y.sum():11,} {a:10.6f} {b:9.6f} {b - a:+10.6f}",
                flush=True,
            )
