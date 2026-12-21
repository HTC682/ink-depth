"""Package one fixed example per surface. Labels are scored on the central 256 square."""

import argparse
from pathlib import Path

import numpy as np
import zarr
from numcodecs import Blosc

from prepare import SURFACES


def package(data, name, path):
    src = data / "pilot" / name
    meta = np.load(src / "geometry.npz")
    y, x = meta["cores"][0]
    r, c = np.array([y, x]) - meta["origin"]
    context = np.s_[:, r - 64 : r + 320, c - 64 : c + 320]
    center = np.s_[r : r + 256, c : c + 256]
    assert meta["valid"][center].all()
    attrs = {
        "source": "https://huggingface.co/buckets/scrollprize/datasets/tree/"
        + SURFACES[name],
        "native_zyx_center_plane": 32,
        "xy_factor": 4,
        "top_left_yx_pooled": [int(y) - 64, int(x) - 64],
        "scored_yx": [64, 64, 320, 320],
        "license": "CC BY-NC 4.0, see DATA.md",
        "purpose": "Evaluation only",
        "credit": "Vesuvius Challenge. Windowing and 4x4 sums by HTC682 with OpenAI Codex.",
    }
    with zarr.storage.ZipStore(path, mode="w") as store:
        g = zarr.create_group(store=store, zarr_format=2, attributes=attrs)
        codec = Blosc(cname="zstd", clevel=5, shuffle=Blosc.SHUFFLE)
        for key, file in [("xy_sum", "sums.npy"), ("overview", "overview.npy")]:
            a = np.load(src / file, mmap_mode="r")[context].copy()
            g.create_array(key, data=a, chunks=(len(a), 128, 128), compressor=codec)
        counts = meta["votes"][center]
        g.create_array("ink_count", data=counts, compressor=codec)
        for key in ("inklabels", "validation_mask"):
            m = np.zeros((65, 384, 384), np.uint8)
            m[32, 64:320, 64:320] = counts >= 8 if key == "inklabels" else 1
            g.create_array(key, data=m, chunks=(65, 128, 128), compressor=codec)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("prepared"))
    cli.add_argument("--out", type=Path, default=Path("samples"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in SURFACES:
        target = args.out / f"{name}.zarr.zip"
        package(args.data, name, target)
        print(name, target.stat().st_size, flush=True)
