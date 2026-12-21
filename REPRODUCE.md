# Reproduce Ink Depth

Start in the repository root. The commands below use a POSIX shell and Python 3.12.13. Tests, score recomputation and the HTML viewer work offline after installation. Neural inference needs the separately downloaded network code and weights. We used macOS arm64, PyTorch with Metal (`mps`), batch size eight and float32 inference. Other devices may give small numeric differences.

## 1. Check the published result

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python scores.py
python sensitivity.py
```

The tests cover sampling geometry, average pooling, padding, masks, score ties and the three sample files. The score check reads unrounded probabilities, reconstructs the masks and verifies AP, best F0.5 and recall at precision ≥ 0.8 against the CSVs. For the two held surfaces the output includes these rows.

```text
0841    full     1,529,624   0.646640  0.674996  +0.028355
0841    outside    986,711   0.641904  0.652660  +0.010756
0009b   full       791,464   0.774800  0.817795  +0.042995
0009b   outside    274,931   0.672837  0.738705  +0.065868
```

Differences are computed before rounding. You can also select one surface with `python scores.py --surface 0841`.

## 2. Run the detector

Use the project root as the working directory. Install the research dependencies into the environment above. The pinned sparse checkout supplies the original model definition. Both checkpoints are fetched directly from the model publisher. [infer.py](infer.py) verifies their SHA-256 digests before loading the state dictionaries with `weights_only=True`.

```sh
python -m pip install -r requirements-research.txt
git init villa
git -C villa remote add origin https://github.com/ScrollPrize/villa.git
git -C villa sparse-checkout init --cone
git -C villa sparse-checkout set vesuvius/src/vesuvius/data \
  vesuvius/src/vesuvius/utils vesuvius/src/vesuvius/ink_detection \
  vesuvius/src/vesuvius/models/build vesuvius/src/vesuvius/models/configuration \
  vesuvius/src/vesuvius/models/networks vesuvius/src/vesuvius/models/utilities
git -C villa fetch --filter=blob:none --depth 1 origin 728f25be9a086c530cfaed82836b3da0036dc1db
git -C villa checkout --detach FETCH_HEAD
export PYTHONPATH="$PWD/villa/vesuvius/src"
mkdir -p weights
for seed in 42 43
do
  curl -fL --retry 2 "https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed${seed}/step-075000.pth" -o "weights/seed${seed}.pth"
done
```

Choose `cpu`, `mps` or a compatible CUDA device. Restore `PYTHONPATH` if you open a new shell.

```sh
device=cpu
python infer.py samples/0841.zarr.zip sample.tif --direction reverse --device "$device"
python - <<'PY'
import tifffile, zarr
from depth import precision_metrics
with zarr.storage.ZipStore("samples/0841.zarr.zip", mode="r") as store:
    group = zarr.open_group(store=store, mode="r")
    y = group["ink_count"][:] >= 8
p = tifffile.imread("sample.tif")[64:320, 64:320]
print(precision_metrics(y, p))
PY
```

Compare the tuple with the last three columns of the `0841,core1,mixed,both,reverse` row in [the pilot CSV](scores/0841-pilot.csv). For the equal-cost control add `--method shift`. To read your own data use a local Zarr group containing a `0` array of uint8 data in 65 × Y × X order, with the surface on plane 32. Provide a rectangular `--roi` in pooled pixels, at least 128 × 128. Only complete 4 × 4 cells are used. To reduce edge effects, request 64 extra pooled pixels of context on each side and trim the result.

## 3. Rebuild the data and experiments

This part downloads public annotations and intersecting CT chunks from the [dataset bucket](DATA.md). For all three surfaces allow about 9 GB of source downloads and several more GB of working space. No login or training is required. Begin with a single surface or just the pilot if storage or compute is limited. A full run requires many forward passes. The scripts below write regenerated outputs to a new directory to preserve the distributed results.

```sh
mkdir -p rerun
for name in 0841 0009b 0500p2
do
  python prepare.py "$name"
  python study.py "$name" --device "$device"
  python scores.py --surface "$name" --report pilot --out rerun/scores
  python prepare.py "$name" --full
  python study.py "$name" --device "$device" --full
  python scores.py --surface "$name" --report full --out rerun/scores
done
python scores.py --out rerun/scores
python samples.py --out rerun/samples
MPLBACKEND=Agg python panels.py --out rerun/figures
cp compare.html.in DATA.md rerun/
(cd rerun && python ../viewer.py)
```

Compare CSVs numerically. ZIP timestamps and plotting metadata can differ. The bucket may change. [prepare.py](prepare.py) verifies that the overview matches the initial native planes to within two intensity units. For the full experiment, these are the SHA-256 digests of the prepared `sums.npy` files, including their NumPy headers.

| Surface | Native chunks | Overview chunks | Mean absolute intensity difference | SHA-256 |
|---|---:|---:|---:|---|
| 0500p2 | 4,572 | 317 | 0.32634 | `84a6bbf052cfba4094da11bd76d1448756e457f3562530f9262153de48fd7964` |
| 0841 | 2,424 | 172 | 0.32691 | `2e3126518d32a25b1a6c08f4f46f48531c34cd85005d44ebf4059283f4e901b5` |
| 0009b | 1,520 | 113 | 0.32650 | `18d6c6d8d303394ab34611106af233a8c7f764eabcc18762635e431c7f4b2e9e` |

## Design and controls

The pilot design was recorded locally after trying settings on PHerc0500P2, before inspecting the held ink target TIFFs. We had access to CT and coverage masks. We specified comparisons against centered step 4 and the equal-cost shifted control, with the two-surface mean of per-surface AP as the primary measurement. This was an internal development protocol. The extension to all eligible cells and the ink-count sensitivity analysis came after the pilot. They use the same surfaces.

**Selection.** Count complete 4 × 4 subpixel blocks for both the validation and supervision TIFFs. Start on a 64-pixel grid. Select the first fully valid 256 × 256 core in row-major order, reserve a 64-pixel border around it and reject further windows whose 384 × 384 footprints overlap. Repeat for four windows. In the full experiment use every eligible cell, including partially annotated neighborhoods where the individual scored cells have full coverage. The ink target never enters the network or window selection.

**Input views.** The core family uses the exact XY sums. Round once to nearest even after dividing by 16. `center` selects native planes 24–40. `step2`, `step3` and `step4` change spacing about plane 32. `shift` averages step 4 at offsets −4, 0, +4, replicating end planes when needed. `box` averages planes z−1 through z+2 before rounding. `box_shift` translates that construction by the same offsets. `smooth` uses weights [1, 2, 2, 2, 1] / 8. The pilot also tests the stored `overview` as a depth-layout diagnostic. The network needs an explicit normal direction. We chose reverse for all three based on development and the common reverse-orientation naming of upstream prediction files. No prediction files are fed into the model. The pilot reports both directions and their mean.

**Inference.** Use the two step-75,000 networks in evaluation mode. There is no random augmentation, fine-tuning or per-window parameter selection. Slide 128-pixel square crops at stride 64, adding edge-aligned crops when necessary. Keep crops intersecting the scoring mask. Over the whole 17-plane crop clip intensities at the first and 99th percentiles, subtract the median and divide by 1.4826 times the median absolute deviation. For negligible dispersion fall back to standard deviation with a floor of 10⁻⁶. Average sigmoid outputs with a separable Hann taper normalized to peak one and floored at 0.001. Average maps over views, then over seeds.

**Measurement.** Sort raw float32 scores in descending order, group ties and sum precision times the increment in recall. A surface AP pools all its eligible cells before sorting. Each surface receives equal weight in the reported mean. Best F0.5 and maximum recall at precision ≥ 0.8 search thresholds on the scored data and describe the curve. They do not supply a deployment threshold. The two masks contain spatially correlated strokes, so we do not infer significance from the number of pixels.
