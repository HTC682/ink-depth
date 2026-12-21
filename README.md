# Ink Depth

**Keep the papyrus surface in the middle. Vary how much material the model sees on each side.**

Ink Depth runs the frozen [ScrollPrize 9 µm ink detector](https://huggingface.co/scrollprize/ink_9um) on 65-plane high-resolution surface volumes. It turns native Zarr data into an ink probability TIFF. Each of three views samples 17 planes with a different spacing. All three see the annotated center at exactly the same index. This is an inference recipe anyone can try without training a network.

On all eligible labeled cells of two surfaces held back during development, mean per-surface average precision (AP) rose from **0.7107 to 0.7464** compared with averaging three translated windows. Both methods use the same number of neural network calls. The labels include pseudo-labels. This measures agreement with published masks, with no claim of a new reading.

[Reproduce the results](REPRODUCE.md) · [Data and licensing](DATA.md) · [Download the offline comparison](https://raw.githubusercontent.com/HTC682/ink-depth/main/compare.html)

![First mask-selected windows of three papyri. Each row compares the center CT plane, an overview diagnosis, translated windows, mixed spacing and the published labels.](figures/window-1.png)

Every window selected before the comparison is shown here or in [window 2](figures/window-2.png), [window 3](figures/window-3.png) and [window 4](figures/window-4.png). Each bar spans 0.5 mm. The displayed probabilities use a fixed range of 0.25 to 0.75. Open the downloaded `compare.html` in a browser to inspect all five connected labeled areas on the two held surfaces, including failures. The viewer works offline.

## What changes

The network needs 17 planes. Reducing XY resolution by four does not tell you which 17 Z planes an image pyramid retained. In the three public surface volumes below, the 17 stored overview planes closely match native planes 0 through 16 after XY pooling. The annotated plane is 32. Treating that overview as a centered input misses the region we want. Check the layout of your own volume before using any recipe.

The [upstream isotropic preparation script](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/ink_detection/preprocessing/prepare_9um_isotropic_input.py) pools 84 source planes into 21. These data contain only 65 at native resolution. We implemented a centered four-plane average with replicated ends as one comparison for this setting. The model authors also suggest averaging nearby windows. Our shifted comparison implements that idea at exactly the same cost in forward passes as the proposed method.

1. Sum each 4 × 4 XY cell of the native CT into a 16-bit integer, preserving all 65 depths.
2. Select `z = 32 + d × k` for `k = −8 … 8`. Use `d = 2, 3, 4`, spanning planes 16–48, 8–56 and 0–64. Round each spatial mean once. This deliberately varies the depth scale while leaving XY fixed.
3. Apply the same crop normalization, 128 × 128 network and spatial blending to each view. Average the sigmoid maps over views and both released checkpoints. For the surfaces here we reverse Z before inference. Verify the normal direction on other segments.

The reusable functions live in [depth.py](depth.py) and [infer.py](infer.py). After [installing the network and weights](REPRODUCE.md#2-run-the-detector), try a bundled example or a local native-resolution group.

```sh
python infer.py samples/0841.zarr.zip mixed.tif --direction reverse
python infer.py my-surface.zarr region.tif --roi 640 3648 384 384 --direction reverse --method step3
```

The second command uses pooled row, column, height and width. The TIFF has one float32 value per pooled position. `step3` uses a third of the forward passes of `mixed` with both checkpoints. It is a good first experiment when processing time matters.

## Results on the public ink labels

We selected the method on PHerc0500P2. For each held surface we first scored four non-overlapping 256 × 256 cores selected using validation and supervision masks alone. Then we extended the test to all eligible cells on the same two surfaces, including the pilot. Each cell needs 16 of 16 valid subpixels in both masks. Eight or more labeled ink subpixels count as positive. The same pixels, crops, checkpoints and orientation are used across methods. **Full** refers only to these eligible areas of the named segments.

| Reverse Z, both seeds | Views per seed | PHerc0841 w00 | PHerc0009B | Mean AP |
|---|---:|---:|---:|---:|
| Step 4 | 1 | 0.6356 | 0.7681 | 0.7019 |
| Step 3 | 1 | 0.6628 | **0.8188** | 0.7408 |
| Shifted four-plane means | 3 | 0.6420 | 0.7767 | 0.7093 |
| Shifted step 4 | 3 | 0.6466 | 0.7748 | 0.7107 |
| Mixed spacing | 3 | **0.6750** | 0.8178 | **0.7464** |

| Scored area | Cells | Positive | Shifted step 4 AP | Mixed AP | Change |
|---|---:|---:|---:|---:|---:|
| PHerc0841 pilot | 262,144 | 66,315 | 0.7358 | 0.7823 | +0.0465 |
| PHerc0009B pilot | 262,144 | 58,800 | 0.7983 | 0.8532 | +0.0549 |
| PHerc0841 full | 1,529,624 | 340,776 | 0.6466 | 0.6750 | +0.0284 |
| PHerc0009B full | 791,464 | 177,902 | 0.7748 | 0.8178 | +0.0430 |
| PHerc0841 outside pilot footprints | 986,711 | 193,626 | 0.6419 | 0.6527 | +0.0108 |
| PHerc0009B outside pilot footprints | 274,931 | 48,527 | 0.6728 | 0.7387 | +0.0659 |

The development surface PHerc0500P2 went from 0.7276 to 0.7702 on its pilot and from 0.7405 to 0.7731 across 2,797,764 eligible cells. It is excluded from the mean above.

As a sensitivity check, we required 1, 4, 8, 9, 12 or 16 ink subpixels out of 16. The full-mask AP gain ranged from +0.0279 to +0.0287 on PHerc0841 and +0.0424 to +0.0432 on PHerc0009B. Run [sensitivity.py](sensitivity.py) to check.

The outside rows exclude all four 384 × 384 input footprints, including the 64-pixel margins. Adjacent predictions can still share context. The three sets of rows overlap and must not be combined. The [score files](scores) give all seeds, controls, orientations tested and the development results. The full paired vectors allow an offline check of every cell in the last four rows.

## Where it fails

- Six of eight held pilot cores improved. AP fell from 0.8083 to 0.7982 on PHerc0841 core 2 and from 0.9696 to 0.9587 on PHerc0009B core 3. Step 3 alone slightly outperformed the mixture on the full PHerc0009B mask.
- Higher AP need not help at a required precision. Outside the PHerc0841 pilot footprints, recall at precision ≥ 0.8 fell from 0.3090 to 0.1639. On PHerc0009B outside the pilot, best F0.5 fell from 0.6807 to 0.6702. Inspect the curves or calibrate on separate data before choosing a threshold.
- Orientation matters. On PHerc0009B the forward pilot comparison went from 0.4048 to 0.3410. Choose the direction from the geometry or independent development data.
- Two held surfaces contain many correlated pixels and few distinct strokes. The annotated areas were selected by others. Iterative labeling can favor particular models. The [model card](https://huggingface.co/scrollprize/ink_9um) names four other scrolls for training, which cannot establish independence from all prior work.

## Credit

HTC682 used OpenAI Codex for study design, implementation, execution, analysis, visualization and writing. The scans, annotations, model architecture and weights come from the Vesuvius Challenge and its contributors. Original software and documentation use the [MIT license](LICENSE). The data, figures and embedded viewer data use [CC BY-NC 4.0 with attribution](DATA.md). This project is independent of the challenge organizers.
