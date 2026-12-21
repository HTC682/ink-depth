"""Reproduce sliding-window baselines and mixed-spacing predictions."""

import argparse
from pathlib import Path

import numpy as np

from depth import GROUPS, sample
from prepare import SURFACES

PILOT = (
    "overview",
    "center",
    "box",
    "smooth",
    "step4",
    "step2",
    "step3",
    "minus",
    "plus",
)
FULL = (
    "step4",
    "step2",
    "step3",
    "minus",
    "plus",
    "box",
    "box_minus",
    "box_plus",
    "overview",
)


def predict_study(data, out, weights, device, full):
    from infer import CHECKPOINTS, load_model, predict

    sums = np.load(data / "sums.npy", mmap_mode="r")
    geometry = np.load(data / "geometry.npz")
    valid = geometry["valid"]
    coords = geometry["coords"]
    views = FULL if full else PILOT
    out.mkdir(parents=True, exist_ok=True)
    for seed in CHECKPOINTS:
        model = load_model(weights, seed, device)
        for key in views:
            volume = (
                np.load(data / "overview.npy")
                if key == "overview"
                else sample(sums, key)
            )
            for direction in ["reverse"] if full else ["forward", "reverse"]:
                path = out / f"{key}-{seed}-{direction}.npy"
                p = predict(model, device, volume, coords, direction == "reverse")[
                    valid
                ]
                if not np.isfinite(p).all():
                    raise ValueError(path)
                np.save(path, p)
                print("Saved", path, flush=True)
            del volume


def read(out, key, seed, direction):
    if direction == "average":
        return (read(out, key, seed, "reverse") + read(out, key, seed, "forward")) / 2
    if seed == "both":
        return (read(out, key, 42, direction) + read(out, key, 43, direction)) / 2
    if key in GROUPS:
        return np.mean([read(out, v, seed, direction) for v in GROUPS[key]], axis=0)
    return np.load(out / f"{key}-{seed}-{direction}.npy", mmap_mode="r")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("surface", choices=SURFACES)
    cli.add_argument("--data", type=Path, default=Path("prepared"))
    cli.add_argument("--out", type=Path, default=Path("predictions"))
    cli.add_argument("--weights", type=Path, default=Path("weights"))
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--full", action="store_true")
    args = cli.parse_args()
    slug = Path("full" if args.full else "pilot") / args.surface
    predict_study(
        args.data / slug, args.out / slug, args.weights, args.device, args.full
    )
