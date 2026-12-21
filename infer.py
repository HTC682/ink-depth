"""Inference with frozen ScrollPrize ink_9um checkpoints, on a sample or a local surface."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import tifffile
import torch
import zarr

from depth import GROUPS, VIEWS, anchors, sample, spatial_sum

CHECKPOINTS = {
    42: "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab",
    43: "2aeaa85a35ef28d7bc7bf3e848c4a6a91385e9132710927fdba41133c4ecb28f",
}


def load_model(folder, seed, device):
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model

    path = Path(folder) / f"seed{seed}.pth"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINTS[seed]:
            raise ValueError(f"Unexpected checksum for seed {seed}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(InkConfig.from_mapping(state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def normalize(a):
    # Obtain linear-interpolated quantiles from the 8-bit histogram.
    hist = np.bincount(a.ravel(), minlength=256)
    c = hist.cumsum()
    t = np.array([0.01, 0.5, 0.99]) * (a.size - 1)
    low = t.astype(int)
    frac = t - low
    x0 = c.searchsorted(low, side="right")
    x1 = c.searchsorted(low + 1, side="right")
    lo, med, hi = x0 + (x1 - x0) * frac
    z = np.clip(np.arange(256), lo, hi) - med
    order = abs(z).argsort()
    cumulative = hist[order].cumsum()
    q = np.array([(a.size - 1) // 2, a.size // 2])
    scale = 1.4826 * abs(z[order[cumulative.searchsorted(q, side="right")]]).mean()
    if scale < 1e-6:
        scale = max(1e-6, float(z[a].std()))
    return (z / scale).astype(np.float32)[a]


@torch.inference_mode()
def predict(model, device, volume, positions, reverse, batch=8):
    if volume.dtype != np.uint8 or volume.shape[0] != 17:
        raise ValueError("The network takes 17 uint8 layers before normalization")
    if reverse:
        volume = volume[::-1]
    out = np.zeros(volume.shape[1:], np.float32)
    weight = np.zeros_like(out)
    edge = np.hanning(128)
    blend = np.maximum(0.001, np.outer(edge, edge) / edge.max() ** 2).astype(np.float32)
    for i in range(0, len(positions), batch):
        coords = positions[i : i + batch]
        crops = [normalize(volume[:, r : r + 128, c : c + 128]) for r, c in coords]
        y = model(torch.from_numpy(np.stack(crops)[:, None]).to(device))
        if isinstance(y, dict):
            y = y["ink"]
        if isinstance(y, list):
            y = y[0]
        prob = y.float().sigmoid().cpu().numpy()[:, 0]
        for (r, c), p in zip(coords, prob, strict=True):
            out[r : r + 128, c : c + 128] += p * blend
            weight[r : r + 128, c : c + 128] += blend
    return out / np.maximum(weight, 1e-6)


def read_sums(path, roi):
    if path.suffix == ".zip":
        with zarr.storage.ZipStore(path, mode="r") as store:
            return zarr.open_group(store=store, mode="r")["xy_sum"][:]
    if roi is None:
        raise ValueError(
            "For native input specify --roi row col height width in pooled pixels"
        )
    r, c, h, w = roi
    if min(r, c) < 0 or min(h, w) < 128:
        raise ValueError("Invalid crop")
    source = zarr.open_array(str(path / "0"), mode="r")
    if r + h > source.shape[1] // 4 or c + w > source.shape[2] // 4:
        raise ValueError("Crop exceeds surface")
    out = np.empty((65, h, w), dtype=np.uint16)
    for i in range(0, h, 128):
        out[:, i : i + 128] = spatial_sum(
            source[:, 4 * (r + i) : 4 * (r + min(i + 128, h)), 4 * c : 4 * (c + w)]
        )
    return out


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source", type=Path, help="Provided sample zip or 65-plane native Zarr group"
    )
    cli.add_argument(
        "output",
        type=Path,
        help="Float32 TIFF, at one quarter the native XY resolution",
    )
    cli.add_argument(
        "--roi", type=int, nargs=4, metavar=("ROW", "COL", "HEIGHT", "WIDTH")
    )
    cli.add_argument("--weights", type=Path, default=Path("weights"))
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--method", choices=[*GROUPS, *VIEWS], default="mixed")
    cli.add_argument("--direction", choices=("forward", "reverse"), required=True)
    args = cli.parse_args()
    sums = read_sums(args.source, args.roi)
    locations = anchors(sums.shape[1:])
    views = GROUPS.get(args.method, (args.method,))
    results = []
    for seed in CHECKPOINTS:
        model = load_model(args.weights, seed, args.device)
        maps = [
            predict(
                model,
                args.device,
                sample(sums, v),
                locations,
                args.direction == "reverse",
            )
            for v in views
        ]
        results.append(np.mean(maps, axis=0))
    tifffile.imwrite(args.output, np.mean(results, axis=0), photometric="minisblack")


if __name__ == "__main__":
    run()
