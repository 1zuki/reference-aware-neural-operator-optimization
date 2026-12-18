# Phase A: what improved, and where?

19 December 2026 · exploratory frozen-checkpoint validation · manuscript baseline `3b3b93b`

ConFIG–AdamW improved late field reconstruction. Its gains did not clearly increase with numerical disagreement, and its peak predictions did not clearly improve. The selected models showed strong positive batch-gradient alignment. These data do not establish that resolving gradient conflicts caused the gain.

## Scope

All 26 retained models predicted 1,000 validation scenarios × 3 references × 50 frames: 78,000 trajectories. Every replayed row matched the archived normalized relative L2 score to within 0.000001. No training, checkpoint reselection or test access occurred. The same validation population informed checkpoint selection.

The primary comparison pairs seeds 36, 67, 101 and 137. We average paired differences across references and seeds within each scenario. Intervals are pointwise 95% percentile intervals from 5,000 scenario resamples. They condition on the available checkpoints and fixed subgroup definitions. They do not account for seed uncertainty, multiple comparisons or checkpoint selection.

![Target disagreement, pair cosines and minimum alignment](diagnostics.png)

## 1. Does target disagreement predict the gain?

For each reference pair, divide the norm of the difference between original-scale elevation trajectories by their average norm. Average the three ratios. Gain is AdamW minus ConFIG normalized relative L2, so positive is better for ConFIG. Mean gain was 0.00675 (SD 0.01885, median 0.00697). These equal-scenario means differ from the manuscript's pooled norm ratios.

| Disagreement | Scenarios | Mean gain | 95% interval |
|---|---:|---:|---:|
| Lowest quarter | 250 | 0.00758 | 0.00507 to 0.01011 |
| Second | 250 | 0.00690 | 0.00467 to 0.00908 |
| Third | 250 | 0.00536 | 0.00290 to 0.00767 |
| Highest quarter | 250 | 0.00716 | 0.00490 to 0.00939 |
| Highest minus lowest | — | −0.00042 | −0.00379 to 0.00294 |

Pearson r was −0.025 (−0.088 to 0.036); Spearman ρ was −0.022 (−0.085 to 0.040). Adjusting for log mean squared target elevation, source strength and five terrain categories gave −0.00018 per SD of disagreement (−0.00210 to 0.00167). Two seed slopes were positive and two negative. The quartile pattern and residual RMS range (0.0179–0.0197) do not suggest a large monotonic effect. This does not exclude local effects at particular times or locations.

## 2. Do the gradients conflict on matched scenarios?

At each of eight checkpoints, use the same 50 random batches of 20 scenarios, with identical inputs across references. Differentiate each reference's training loss over all model parameters, including both components of complex weights. Compare arithmetic averaging and ConFIG on the **same gradients**, before adaptive scaling. No optimizer step is taken.

| Checkpoint family | Negative pair cosines | H–M | H–B | M–B | Weakest cosine: mean rule → ConFIG |
|---|---:|---:|---:|---:|---:|
| AdamW | 0/600 | 0.950 | 0.846 | 0.915 | 0.9484 → 0.9587 |
| ConFIG–AdamW | 0/600 | 0.951 | 0.843 | 0.914 | 0.9471 → 0.9580 |

H, M and B denote Hydrostatic, MUSCL-HR and Boussinesq. The last column averages the minimum cosine between the proposed direction and the three gradients in each batch. ConFIG raised that minimum but lowered the average cosine across references (0.9658 → 0.9587 and 0.9653 → 0.9580). This is a trade-off in alignment, not direct evidence about the actual AdamW displacement. These 1,200 measurements are dependent. Batch averaging can hide individual conflicts, and selected checkpoints cannot recover early training dynamics.

## 3. Does better field reconstruction improve peak predictions?

We reversed training normalization using `eta = 0.009740308388056097 × normalized + 0.001102345260034239`. Elevation is in original benchmark units, not verified metres. A frame spans 8.4 benchmark time units. Deltas below are **ConFIG minus AdamW**, so negative means less error.

| Metric | AdamW | ConFIG | Difference [95% interval] |
|---|---:|---:|---:|
| Absolute global crest error | 0.010638 | 0.010651 | +0.000014 [−0.000106, +0.000131] |
| Absolute crest timing error, frames | 0.5139 | 0.5103 | −0.0036 [−0.0415, +0.0329] |
| Cellwise maximum map MAE | 0.003052 | 0.003036 | −0.000016 [−0.000041, +0.000008] |
| Frames 41–50 RMSE | 0.001432 | 0.001373 | −0.000059 [−0.000065, −0.000053] |
| Extreme crest shortfall | 0.018501 | 0.018454 | −0.000047 [−0.000648, +0.000549] |

The crest is the maximum signed elevation across cells and frames. Timing uses the first frame attaining the global maximum, not a gauge arrival. The map takes each cell's maximum over time. Late RMSE averages per-trajectory RMSE and decreased 4.13% with ConFIG, on all four seeds. Shortfall is max(true crest − predicted crest, 0). The extreme subset consists of the 100 largest scenario crests across all references, distinct from the paper's 250 strongest source coefficients. No physical observations were used.

Secondary paired late RMSE differences were −0.000032 for CAGrad–AdamW and −0.000012 for PCGrad–AdamW versus AdamW. CAGrad–Adam duplicates the CAGrad–AdamW control on shared seeds. Against its configured CAGrad–Adam control on seeds 18, 101 and 137, MAdam decreased late RMSE by 0.000026 but increased extreme shortfall by 0.000631 [0.000259, 0.000982]. All three shortfall differences were positive. Treat this as a follow-up signal, not an independent confirmation.

## Reproduction

From the project root with the existing campaign, conditioned validation shards and training normalization installed:

```sh
.venv/bin/python scripts/run_phase_a.py
uv run --no-project --python 3.12 --with numpy==2.5.5 --with scipy==1.18.1 --with matplotlib==3.11.2 python scripts/summarize_phase_a.py
.venv/bin/python -m pytest -q tests/test_phase_a.py tests/test_published_gradients.py
```

The replay uses the local Linux data layout and CUDA PyTorch 2.14.1. Batch order and bootstrap generator seed: 20261219. Intermediate NPZ files remain local. [Aggregate results](summary.json) include per-seed estimates, secondary controls and bootstrap intervals. The statistical workflow used [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
