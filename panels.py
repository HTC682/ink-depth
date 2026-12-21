"""Render the preselected pilot windows from unthresholded probabilities."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from depth import precision_metrics
from study import read

NAMES = {"0841": "PHerc0841", "0009b": "PHerc0009B", "0500p2": "PHerc0500P2"}
PITCH = {"0841": 2.403, "0009b": 2.401, "0500p2": 2.215}
INK = "#102c34"
ACCENT = "#006b58"


def crop(root, name, index):
    folder = root / "prepared" / "pilot" / name
    scores = root / "predictions" / "pilot" / name
    meta = np.load(folder / "geometry.npz")
    r, c = meta["cores"][index] - meta["origin"]
    y, x = np.where(meta["valid"])
    inside = (y >= r) & (y < r + 256) & (x >= c) & (x < c + 256)
    sl = np.s_[r : r + 256, c : c + 256]
    ct = np.load(folder / "sums.npy", mmap_mode="r")[32][sl].astype(np.float32) / 16
    labels = meta["votes"][sl] >= 8
    predictions = [
        read(scores, v, "both", "reverse")[inside].reshape(256, 256)
        for v in ("overview", "shift", "mixed")
    ]
    return [ct, *predictions, labels]


def render(root, names, index, path):
    n = len(names)
    height = 2.78 * n + 1.55
    fig = plt.figure(figsize=(14.8, height), facecolor="#f7f8f5")
    fig.text(
        0.024,
        1 - 0.38 / height,
        "Which depth samples help an ink detector?",
        size=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.024,
        1 - 0.70 / height,
        f"Window {index + 1} of 4 per surface   /   Identical 256 × 256 fields   /   Reverse depth, both frozen models",
        size=11,
        color="#44585d",
    )
    heads = [
        "CT at z = 32",
        "Stored overview",
        "Shifted windows",
        "Mixed spacing",
        "Published labels",
    ]
    for col, head in enumerate(heads):
        fig.text(
            0.13 + col * 0.172 + 0.079,
            1 - 1.05 / height,
            head,
            ha="center",
            size=12,
            weight="bold",
            color=ACCENT if col == 3 else INK,
        )
    for j, name in enumerate(names):
        row = crop(root, name, index)
        y = 1 - (3.52 + j * 2.78) / height
        fig.text(
            0.024, y + 1.29 / height, NAMES[name], color=INK, size=11, weight="bold"
        )
        fig.text(
            0.024,
            y + 1.05 / height,
            "Development" if name == "0500p2" else "Held surface",
            size=9,
            color="#44585d",
        )
        for i, a in enumerate(row):
            x = 0.13 + i * 0.172
            ax = fig.add_axes((x, y, 0.158, 2.3384 / height))
            if i == 0:
                ax.imshow(a, cmap="gray", vmin=24, vmax=192, interpolation="none")
                line = 0.5 * 1000 / (4 * PITCH[name])
                ax.plot([12, 12 + line], [240, 240], color="white", lw=3)
                caption = "Bar  0.5 mm"
            elif i == 4:
                ax.imshow(a, cmap="gray_r", vmin=0, vmax=1, interpolation="none")
                caption = f"Positive  {a.mean():.1%}"
            else:
                ax.imshow(a, cmap="gray_r", vmin=0.25, vmax=0.75, interpolation="none")
                caption = f"AP  {precision_metrics(row[-1], a)[0]:.3f}"
            ax.set_axis_off()
            fig.text(
                x + 0.079,
                y - 0.22 / height,
                caption,
                ha="center",
                size=10,
                weight="bold" if i == 3 else "normal",
                color=ACCENT if i == 3 else INK,
            )
    fig.text(
        0.024,
        0.14 / height,
        "Darker output indicates higher predicted ink probability. Display range 0.25–0.75. AP uses raw probabilities. Data from Vesuvius Challenge, CC BY-NC 4.0.",
        size=9,
        color="#44585d",
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("."))
    cli.add_argument("--out", type=Path, default=Path("figures"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for i in range(4):
        render(args.folder, list(NAMES), i, args.out / f"window-{i + 1}.png")
