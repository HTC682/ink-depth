# Sources, changes and licenses

The [MIT license](LICENSE) covers the new software and written instructions. The sample archives, numeric results, figures and data embedded in the HTML viewer are shared under [Creative Commons Attribution-NonCommercial 4.0](https://creativecommons.org/licenses/by-nc/4.0/), subject to applicable upstream asset terms. Preserve the attribution below, link to the license and identify any further changes. The organizers and data providers have not endorsed this work.

## CT and annotation credit

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri.* Vesuvius Challenge.

The Vesuvius Challenge team and contributors supplied the surfaces and annotations. See the [citation and license policy](https://scrollprize.org/data#how-to-cite), [July 2026 ink labels description](https://scrollprize.org/data_datasets#ink-labels-2026-07) and [public dataset bucket](https://huggingface.co/buckets/scrollprize/datasets/tree/ink). We used the following directories on 21 December 2026. The short IDs in the repository refer to these specific surfaces.

| ID | Volume directory | Native pitch used for the scale bars | Role |
|---|---|---:|---|
| `0500p2` | [ink/0500p2/-1](https://huggingface.co/buckets/scrollprize/datasets/tree/ink/0500p2/-1) | 2.215 µm | Development |
| `0841` | [ink/841/w00](https://huggingface.co/buckets/scrollprize/datasets/tree/ink/841/w00) | 2.403 µm | Held during method selection |
| `0009b` | [ink/0009b/auto_grown_20250919055754487_inp_hr_2um](https://huggingface.co/buckets/scrollprize/datasets/tree/ink/0009b/auto_grown_20250919055754487_inp_hr_2um) | 2.401 µm | Held during method selection |

For each directory, the CT group is the final path component plus `.zarr`. The experiment reads arrays `0` and `2`. Mask TIFFs append `_validation_mask_v2.tif`, `_supervision_mask_v2.tif` or `_inklabels_v2.tif` to the stem, dropping the trailing `_2um` for PHerc0009B. These public ink targets combine hand-marked strokes and iterative pseudo-labeling. An individual pixel can be wrong. There is no independent infrared image of ink inside these closed scrolls.

## What was changed

HTC682, assisted by OpenAI Codex, selected windows by mask coverage, summed the native CT over 4 × 4 spatial cells, cropped the overview, reduced mask coverage to counts, computed frozen-model scores and prepared the displays. No image of a letter was drawn, filled in or manually altered. Nominal pitch times four converts pooled pixels to distance along a surface. Surface parametrization can distort that distance.

Each file in [samples](samples) is a Zarr v2 ZipStore for evaluation. It contains the first selected window on that surface. The origin in its attributes is a row and column in the pooled grid. Arrays are in ZYX order unless otherwise specified.

| Array | Shape | Contents |
|---|---|---|
| `xy_sum` | 65 × 384 × 384 | Exact uint16 sums, range 0–4080. Divide by 16 for the mean |
| `overview` | 17 × 384 × 384 | Corresponding stored level 2 intensities |
| `ink_count` | 256 × 256 | Positive subpixels per cell inside the pilot core |
| `inklabels` | 65 × 384 × 384 | Binary core mask at Z = 32 |
| `validation_mask` | 65 × 384 × 384 | Only the central 256 × 256 on plane 32 is scored |

Positions outside the validation mask have no target here. A zero there does not indicate an ink-free surface. These examples derive from validation regions. Keep them out of any training set intended for comparison on these regions.

Each [paired score archive](scores) contains a cropped 2D `valid` mask, its global pooled `origin`, the four core origins `cores`, and three aligned 1D arrays in NumPy row-major mask order. `votes` holds positive subpixel counts. `shift` and `mixed` hold unquantized float32 model outputs. The HTML viewer uses 8-bit images for display only.

## Models and code

We use the Vesuvius Challenge [ink_9um model release](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) and the [villa model implementation](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection). Download them separately under their upstream licenses. The model card and [ink_9um labels](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um) name PHerc0139, PHerc1667, PHercParis4 and PHerc0814. We trained no model, made no new pseudo-labels and used no upstream prediction images as features.

OpenAI Codex helped design the experiments, write and run the code, analyze results and prepare the documentation and visualizations.
