# CoRUB

**Confusion Relation Learning with Update Budgeting for Semantic Segmentation**

This dataset accompanies the paper's six tables. It includes the validation scores for three paired training runs, the results of two additional matched comparisons, and measurements of how candidate loss coefficients change AdamW updates in the backbone and segmentation head.

## Recompute the summaries

Run the following command in this directory with Python 3.9 or later. It uses only the standard library.

```sh
python verify.py
```

The script computes paired differences in mean intersection over union (mIoU), reconstructs the calibration results from individual batches and checks the other tabulated summaries. It runs offline on a CPU. This release contains numerical results and the analysis script. It does not include trained weights, training software, images, masks or raw prediction files.

## Which runs belong together?

| Experiment | What the measurements describe |
| --- | --- |
| Table 1 | Single-scale validation results for five model and dataset combinations. The 46.07 score for OffSeg-T on ADE20K comes from a separate run with seed 617429046. |
| Tables 2 and 3 | OffSeg-T on ADE20K after 160,000 updates, evaluated at a single scale. Compare objectives within each seed. Table 3 uses only the first seed. |
| Figure 2 and Table 4 | Three independent OffSeg-T runs on ADE20K that stopped at calibration after 16,000 cross-entropy updates. These runs repeat the seed IDs in Table 2 but have separate model and optimizer states. They have no 160,000-update endpoints. |
| Table 5 and directional errors | Aggregate class and error statistics for the Table 2 comparison between cross-entropy plus Lovász-Softmax and full CoRUB. |
| Table 6 | A separate training-step timing test. Its coefficients and timing samples belong to that test alone. |

The order of the three seeds in the paper is **800546295**, **553418923**, **836029426**. The reported tables and endpoint summaries supply the accuracy, error and timing values. The two calibration files contain numeric fields extracted from the independent calibration records. The script checks the arithmetic of the supplied measurements. Recomputing segmentation accuracy from images would require predictions and labels.

## Data dictionary

All CSV files use UTF-8, a header row and decimal points. A field ending in `_pct` is a percentage. A field ending in `_pp` is a difference in percentage points. Empty coefficient or displacement fields indicate that the corresponding term or comparison does not apply.

### Accuracy

- [Table 1](table1_benchmarks.csv) lists the model, dataset, source table, published mIoU, CoRUB mIoU and their difference. Each published result retains the precision and protocol of the original study. Differences from published scores are descriptive comparisons across studies.
- [Matched comparisons](matched_benchmarks.csv) gives the single-scale mIoU for cross-entropy (CE), CE plus Lovász-Softmax and CoRUB under a common protocol within each row. The last column subtracts CE plus Lovász-Softmax from CoRUB.
- [Table 2](table2_paired_endpoints.csv) contains one score per seed and objective. The columns `lambda` and `mu` are the coefficients of Lovász-Softmax and the pair loss, respectively. Three rows marked `reused_corub_endpoint=1` reuse the CoRUB endpoint because the coefficients coincide. Include those rows in the corresponding fixed-rule summaries and count each underlying endpoint only once when counting independent runs.
- [Table 3](table3_objectives.csv) reports the objective, weighting rule or setting and mIoU for seed 800546295. Its reference and full CoRUB scores also appear in Table 2.

| Table 2 objective | Training loss and coefficient choice |
| --- | --- |
| `ce`, `ce_lovasz` | CE alone or CE plus Lovász-Softmax |
| `ce_pair_ub` | CE plus the confusion-weighted pair loss, calibrated against CE |
| `uniform_ub` | CE plus Lovász-Softmax and uniform pairs, calibrated separately |
| `uniform_same_mu` | Uniform pairs with the same coefficients as full CoRUB |
| `corub_init_only` | Confusion-weighted pairs added to CE plus Lovász-Softmax at the gradient-based initial coefficient |
| `corub_fixed_1_2`, `corub_fixed_1_4` | The same objective using one half or one quarter of that initial pair coefficient |
| `corub_ub` | Full CoRUB with update budgeting |

### Calibration

[Batch displacements](calibration_batches.csv) records 32 batches per candidate. [Candidate summaries](calibration_candidates.csv) records the 95th percentiles (q95), coefficients and default decisions. Join the files by `seed`, `stage` and `halvings`. Each stage has nine candidates. A halving count of zero denotes the initial coefficient. The batch index runs from 0 to 31.

Each displacement is the norm of the change in the AdamW step divided by the norm of the reference step for that block. Both calibration files use **fractions**. [Table 4](table4_displacements.csv) reports q95 at the selected coefficients as **percentages**. The `backbone` and `head` columns describe the two parameter blocks.

| Stage | Reference columns | Joint columns |
| --- | --- | --- |
| `lambda` | CE to base (CE plus Lovász-Softmax), limit 0.10 | Unused |
| `mu` | Base to full (base plus pair loss), limit 0.05 | CE to full, limit 0.10 |

Both blocks must satisfy each applicable limit. The largest passing coefficient is selected at each stage. The fields `passes_default` and `selected_default` use 1 for yes and 0 for no. For Figure 2, divide each of the four q95 values at the pair stage by its corresponding limit and take the maximum. Changing the limit on these records only recomputes a calibration decision. It gives no new endpoint accuracy.

### Class statistics and training cost

- [Table 5](table5_frequency_groups.csv) reports the number of classes and mean changes in IoU, precision and recall in each group defined by training pixel frequency. Positive changes favor CoRUB over CE plus Lovász-Softmax. Group IDs reproduce the reported labels. Class membership and the ascending or descending order of the IDs are unavailable in these aggregates.
- [Directional errors](directional_errors.csv) gives the percentage of pixels in each ground-truth class assigned to the named competing class. The difference is CoRUB minus CE plus Lovász-Softmax. Negative values indicate fewer errors.
- [Table 6](table6_step_cost.csv) reports median and q95 training-step time in seconds and peak allocated GPU memory in GiB. The test used OffSeg-T on ADE20K, an A100-SXM4-80GB, FP32, batch size 16 and 512 × 512 crops. It measured 20 synchronized steps after five warm-up steps on eight cached batches. Times cover GPU preprocessing through the AdamW update. They describe individual training steps only.

## Benchmark access and published baselines

Obtain the original images and annotations from the dataset providers under their respective terms.

- [ADE20K, MIT Scene Parsing Benchmark](https://ade20k.csail.mit.edu/)
- [Cityscapes downloads](https://www.cityscapes-dataset.com/downloads/) (account required)
- [COCO-Stuff164K](https://github.com/nightrome/cocostuff)

The published values in Table 1 are attributed to the following sources.

- **OffSeg**, Table 2. Zhang et al., *Revisiting Efficient Semantic Segmentation: Learning Offsets for Better Spatial and Class Feature Alignment*, ICCV 2025.
- **SegFormer**, Table 1(a). Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021.
- **SegNeXt**, Table 9. Guo et al., *SegNeXt: Rethinking Convolutional Attention Design for Semantic Segmentation*, NeurIPS 2022.
