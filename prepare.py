"""Prepare full surfaces or the original mask-selected pilot windows from public CT."""

import argparse
import hashlib
import json
from pathlib import Path

import numcodecs
import numpy as np
import tifffile

from depth import anchors, spatial_sum

# Short ID, source directory, exact volume stem. PHerc0009B mask names omit "_2um".
SURFACES = {
    "0500p2": "ink/0500p2/-1",
    "0841": "ink/841/w00",
    "0009b": "ink/0009b/auto_grown_20250919055754487_inp_hr_2um",
}
SIZE = 256
MARGIN = 64


def fetch(root, keys):
    missing = [(k, root / k) for k in keys if not (root / k).is_file()]
    if missing:
        import huggingface_hub

        for _, dest in missing:
            dest.parent.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(missing), 112):
            huggingface_hub.download_bucket_files(
                "scrollprize/datasets",
                missing[i : i + 112],
                token=False,
                raise_on_missing_files=True,
            )
    return [root / k for k in keys]


def count_mask(path):
    """Count nonzero annotations in complete 4x4 cells without loading the full TIFF."""
    with tifffile.TiffFile(path) as f:
        page = f.pages[0]
        if not (
            page.is_tiled
            and page.dtype == np.uint8
            and len(f.pages) == 1
            and page.tilelength % 4 == 0
            and page.tilewidth % 4 == 0
        ):
            raise ValueError(f"Unsupported mask {path}")
        h, w = page.shape
        out = np.zeros((h // 4, w // 4), np.uint8)
        for tile, pos, _ in page.segments(maxworkers=2):
            if tile is None:
                continue
            r, c = pos[2:4]
            a = min(page.tilelength, h - r) // 4
            b = min(page.tilewidth, w - c) // 4
            if a and b:
                block = tile[0, : a * 4, : b * 4, 0].reshape(a, 4, b, 4)
                out[r // 4 : r // 4 + a, c // 4 : c // 4 + b] = np.count_nonzero(
                    block, axis=(1, 3)
                )
    return out


def windows(valid):
    """Greedy coverage with deterministic ties, rejecting any overlap including context."""
    h, w = valid.shape
    count = np.pad(valid.cumsum(0, dtype="i").cumsum(1, dtype="i"), ((1, 0), (1, 0)))
    n = SIZE
    p = MARGIN
    y, x = np.mgrid[p : h - n - p : 64, p : w - n - p : 64]
    scores = count[y + n, x + n] - count[y, x + n] - count[y + n, x] + count[y, x]
    result = []
    for _ in range(4):
        index = scores.argmax()
        if scores.flat[index] != n * n:
            raise ValueError("Expected four fully covered cores")
        r, c = int(y.flat[index]), int(x.flat[index])
        result.append((r, c))
        scores[(abs(y - r) < n + 2 * p) & (abs(x - c) < n + 2 * p)] = -1
    return result


def chunks(root, key, size, positions):
    meta = json.loads(fetch(root, [key + "/.zarray"])[0].read_text())
    if (
        meta["chunks"] != [size, 128, 128]
        or meta["dtype"] != "|u1"
        or meta["order"] != "C"
        or meta.get("filters")
    ):
        raise ValueError("Unexpected Zarr encoding")
    sep = meta.get("dimension_separator", ".")
    names = [key + "/" + sep.join(map(str, (0, r, c))) for r, c in positions]
    codec = meta["compressor"]
    decode = numcodecs.get_codec(codec).decode if codec else bytes
    for f in fetch(root, names):
        yield np.frombuffer(decode(f.read_bytes()), np.uint8).reshape(meta["chunks"])


def prepare(name, cache, out, full):
    source = SURFACES[name]
    stem = source + "/" + source.split("/")[-1]
    volume = stem + ".zarr"
    masks = [
        stem.removesuffix("_2um") + "_" + s + "_v2.tif"
        for s in ("validation_mask", "supervision_mask", "inklabels")
    ]
    a, b, gt = fetch(cache, masks)
    use = (count_mask(a) == 16) & (count_mask(b) == 16)
    cores = windows(use)
    if not full:
        use[:] = False
        for r, c in cores:
            use[r : r + SIZE, c : c + SIZE] = True
    positions = np.array(anchors(use.shape, use))
    origin = positions.min(0)
    end = positions.max(0) + 128
    if np.any(positions % 32):
        raise ValueError("Expected chunk-aligned patches")
    crop = np.s_[origin[0] : end[0], origin[1] : end[1]]
    coords = positions - origin
    shape = tuple(map(int, end - origin))
    votes = count_mask(gt)[crop]
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / "geometry.npz",
        coords=coords,
        origin=origin,
        cores=cores,
        valid=use[crop],
        votes=votes,
    )
    native = sorted(
        {
            (r // 32 + i, c // 32 + j)
            for r, c in positions
            for i in range(4)
            for j in range(4)
        }
    )
    low = sorted(
        {
            ((r + i) // 128, (c + j) // 128)
            for r, c in positions
            for i in (0, 127)
            for j in (0, 127)
        }
    )
    ct = np.lib.format.open_memmap(
        out / "sums.npy", mode="w+", dtype=np.uint16, shape=(65, *shape)
    )
    print(name, len(native), "native chunks", len(low), "overview chunks", flush=True)
    for (r, c), raw in zip(
        native, chunks(cache, volume + "/0", 65, native), strict=True
    ):
        y, x = np.array([r, c]) * 32 - origin
        ct[:, y : y + 32, x : x + 32] = spatial_sum(raw)
    ct.flush()
    overview = np.zeros((17, *shape), np.uint8)
    for (r, c), block in zip(low, chunks(cache, volume + "/2", 17, low), strict=True):
        y, x = np.array([r, c]) * 128 - origin
        dy, dx = max(0, y), max(0, x)
        dst = overview[:, dy : y + 128, dx : x + 128]
        dst[:] = block[
            :, dy - y : dy - y + dst.shape[1], dx - x : dx - x + dst.shape[2]
        ]
    err = 0.0
    for r, c in native:
        y, x = np.array([r, c]) * 32 - origin
        ix = np.s_[:17, y : y + 32, x : x + 32]
        delta = abs(overview[ix] - ct[ix].astype(np.float32) / 16)
        if delta.max() > 2:
            raise ValueError("Overview depth layout has changed")
        err += float(delta.mean())
    np.save(out / "overview.npy", overview)
    print("Mean intensity difference", err / len(native), flush=True)
    with (out / "sums.npy").open("rb") as f:
        print(
            "XY sums SHA256", hashlib.file_digest(f, "sha256").hexdigest(), flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("surface", choices=SURFACES)
    cli.add_argument("--cache", type=Path, default=Path("cache"))
    cli.add_argument("--out", type=Path, default=Path("prepared"))
    cli.add_argument("--full", action="store_true")
    args = cli.parse_args()
    scope = "full" if args.full else "pilot"
    prepare(args.surface, args.cache, args.out / scope / args.surface, args.full)
