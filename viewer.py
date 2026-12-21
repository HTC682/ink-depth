"""Build an offline browser comparison of all scored areas of the two held surfaces."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from depth import precision_metrics


def regions(name, pitch):
    f = np.load(f"scores/{name}.npz")
    mask = f["valid"]
    values = [f[k] for k in ("shift", "mixed")]
    labels = f["votes"] >= 8
    counts, number = ndi.label(mask)
    numbered = counts[mask]
    for i, window in enumerate(ndi.find_objects(counts), 1):
        m = numbered == i
        valid = counts[window] == i
        truth = labels[m]
        maps = [v[m] for v in values]
        rgba = np.zeros((*valid.shape, 4), np.uint8)
        rgba[valid] = (
            (np.stack([*maps, truth, np.ones(len(truth))], axis=1) * 255)
            .round()
            .astype(np.uint8)
        )
        data = io.BytesIO()
        Image.fromarray(rgba).save(data, format="PNG", compress_level=9)
        yield {
            "name": "PHerc" + name.upper(),
            "index": i,
            "pitch": pitch * 4,
            "origin": (f["origin"] + [s.start for s in window]).tolist(),
            "n": int(m.sum()),
            "positive": int(truth.sum()),
            "ap": [precision_metrics(truth, q)[0] for q in maps],
            "png": base64.b64encode(data.getvalue()).decode("ascii"),
        }
    assert number > 0


if __name__ == "__main__":
    data = [*regions("0841", 2.403), *regions("0009b", 2.401)]
    template = Path("compare.html.in").read_text()
    Path("compare.html").write_text(
        template.replace("/*REGIONS*/[]", json.dumps(data, separators=(",", ":")))
    )
