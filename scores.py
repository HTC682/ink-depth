"""Recompute AP from bundled paired scores or tabulate a complete local run."""

import argparse
import csv
from pathlib import Path

import numpy as np

from depth import precision_metrics
from prepare import SURFACES
from study import FULL, PILOT, read

HEADER = (
    "surface",
    "region",
    "method",
    "seed",
    "direction",
    "n",
    "positive",
    "ap",
    "best_f05",
    "recall80",
)


def regions(meta, full):
    y, x = np.nonzero(meta["valid"])
    y += meta["origin"][0]
    x += meta["origin"][1]
    masks = {}
    outside = np.ones(len(y), bool)
    for i, (r, c) in enumerate(meta["cores"]):
        masks[f"core{i + 1}"] = (y >= r) & (y < r + 256) & (x >= c) & (x < c + 256)
        outside &= ~((y >= r - 64) & (y < r + 320) & (x >= c - 64) & (x < c + 320))
    pilot = np.logical_or.reduce(list(masks.values()))
    if pilot.sum() != 4 * 256 * 256:
        raise ValueError("Pilot coverage changed")
    if full:
        return {"full": np.ones(len(y), bool), "outside": outside}
    return {"pilot": pilot, **masks}


def report(folder, name, out, full):
    scope = Path("full" if full else "pilot") / name
    geometry = np.load(folder / "prepared" / scope / "geometry.npz")
    predictions = folder / "predictions" / scope
    valid = geometry["valid"]
    votes = geometry["votes"][valid]
    labels = votes >= 8
    areas = regions(geometry, full)
    variants = (
        (*FULL, "shift", "box_shift", "mixed") if full else (*PILOT, "shift", "mixed")
    )
    directions = ["reverse"] if full else ["reverse", "forward", "average"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}-{scope.parts[0]}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for seed in ["both", 42, 43]:
            for direction in directions:
                for method in variants:
                    p = read(predictions, method, seed, direction)
                    for area, m in areas.items():
                        y = labels[m]
                        measures = precision_metrics(y, p[m])
                        w.writerow(
                            [
                                name,
                                area,
                                method,
                                seed,
                                direction,
                                len(y),
                                y.sum(),
                                *measures,
                            ]
                        )
    if full:
        np.savez_compressed(
            out / f"{name}.npz",
            valid=valid,
            origin=geometry["origin"],
            cores=geometry["cores"],
            votes=votes,
            shift=read(predictions, "shift", "both", "reverse"),
            mixed=read(predictions, "mixed", "both", "reverse"),
        )


def verify(out, name):
    with (out / f"{name}-full.csv").open() as f:
        rows = {
            (r["region"], r["method"]): r
            for r in csv.DictReader(f)
            if r["seed"] == "both"
        }
    d = np.load(out / f"{name}.npz")
    for region, mask in regions(d, True).items():
        y = d["votes"][mask] >= 8
        results = []
        for method in ["shift", "mixed"]:
            p = d[method][mask]
            row = rows[region, method]
            stats = precision_metrics(y, p)
            if int(row["n"]) != len(y) or int(row["positive"]) != int(y.sum()):
                raise ValueError("Mask count changed")
            expected = [float(row[k]) for k in HEADER[-3:]]
            np.testing.assert_allclose(stats, expected, atol=1e-8, rtol=0)
            results.append(stats[0])
        a, b = results
        print(
            f"{name:7} {region:8} {len(y):9,}   {a:.6f}  {b:.6f}  {b - a:+.6f}",
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--folder",
        type=Path,
        default=Path("."),
        help="Contains prepared/ and predictions/",
    )
    cli.add_argument("--out", type=Path, default=Path("scores"))
    cli.add_argument("--report", choices=["pilot", "full"])
    cli.add_argument("--surface", choices=SURFACES)
    args = cli.parse_args()
    if not args.report:
        print("surface region      pixels   shifted  mixed     delta AP")
    for tag in [args.surface] if args.surface else SURFACES:
        if args.report:
            report(args.folder, tag, args.out, args.report == "full")
        else:
            verify(args.out, tag)
