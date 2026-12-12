# CoRUB

**Confusion Relation Learning with Update Budgeting for Semantic Segmentation**

> **Code availability**
>
> The experimental results are publicly available in this repository. Training and evaluation code will be released upon acceptance of the paper.

CoRUB uses the probability assigned to competing classes to weight a pairwise loss during training. It sets the auxiliary loss coefficients by measuring how much they change the AdamW update in the backbone and segmentation head. The inference network stays unchanged.

This repository contains **10 CSV files** with validation scores, calibration measurements and training costs. The original images and annotations are available from the dataset providers below.

## Official datasets

| Dataset | Official access | What to select |
| --- | --- | --- |
| ADE20K | [MIT CSAIL](https://ade20k.csail.mit.edu/) · [SceneParse150](https://github.com/CSAILVision/sceneparsing) | Use the 150-class scene parsing split. The [MIT download script](https://github.com/CSAILVision/semantic-segmentation-pytorch/blob/master/download_ADE20K.sh) identifies the training and validation archive as `ADEChallengeData2016.zip`. |
| Cityscapes | [Register](https://www.cityscapes-dataset.com/register/) · [Downloads](https://www.cityscapes-dataset.com/downloads/) | Sign in and select the left camera images (`leftImg8bit`) and fine annotations (`gtFine`) for training and validation. |
| COCO-Stuff164K | [Official downloads](https://github.com/nightrome/cocostuff#downloads) · [Label definitions](https://github.com/nightrome/cocostuff/blob/master/labels.md) | Use the COCO 2017 train and validation images with the combined stuff and thing segmentation masks (`stuffthingmaps_trainval2017.zip`) from the 164K release. |

Please follow each provider’s terms of use. This release contains numerical results only.

## Main results

On ADE20K, CoRUB improved single-scale mean intersection over union (mIoU) by **1.44 percentage points** over cross-entropy (CE) plus Lovász-Softmax across three paired OffSeg-T runs. At the same loss coefficients, confusion weighting gained **0.74 points** over uniform pair weighting.

| OffSeg-T on ADE20K at 160K updates | Seed 1 | Seed 2 | Seed 3 | Mean mIoU (%) |
| --- | ---: | ---: | ---: | ---: |
| CE + Lovász-Softmax | 44.24 | 44.58 | 44.45 | 44.42 |
| Uniform pairs, same coefficients as CoRUB | 44.68 | 45.39 | 45.28 | 45.12 |
| **CoRUB** | **45.38** | **46.27** | **45.93** | **45.86** |

The seeds are `800546295`, `553418923` and `836029426`, in that order. Subtracting the CE + Lovász-Softmax row from CoRUB within each seed gives +1.14, +1.69 and +1.48 points. The sample standard deviation of these differences is 0.28 points. [Table 2 data](table2_paired_endpoints.csv) cover all nine settings.

### Matched comparisons across datasets and architectures

Each row uses seed 1 and the same training and single-scale evaluation protocol for all three objectives. The gain is relative to CE + Lovász-Softmax.

| Model | Dataset | Updates | CE | CE + Lovász | CoRUB | Gain (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OffSeg-T | Cityscapes | 80K | 78.91 | 79.46 | **80.31** | +0.85 |
| SegFormer-B0 | ADE20K | 160K | 37.63 | 38.21 | **38.87** | +0.66 |

**Why are there two gains for Cityscapes?** The [matched scores (§4.2, CSV)](matched_benchmarks.csv) give +0.85 points at 80K updates. The [published comparisons (Table 1, CSV)](table1_benchmarks.csv) give +1.41 points against the original OffSeg-T score of 78.9 at 160K updates. Only the first comparison holds the training protocol fixed.

The **46.07** score in Table 1 comes from a separate OffSeg-T run on ADE20K with seed `617429046`. The three paired runs in Table 2 average **45.86**.

## Data guide

**The 16K calibration runs and 160K accuracy runs are independent.** Their seed IDs coincide, but they use different training states. Use the calibration files for Figures 1(b) and 2 and Table 4, and the paired endpoints for Table 2.

All files use UTF-8 and a header row. The suffix `_pct` indicates a percentage and `_pp` a difference in percentage points. Blank coefficient or displacement fields indicate that a term or comparison does not apply.

| Paper location | CSV | Contents |
| --- | --- | --- |
| Table 1 | [Published comparisons](table1_benchmarks.csv) | Five model–dataset combinations, source tables and differences from published scores |
| §4.2 | [Matched comparisons](matched_benchmarks.csv) | Two comparisons with the seed and update count for each |
| Table 2 | [Paired endpoints](table2_paired_endpoints.csv) | Nine objectives or weighting rules across three seeds, including coefficients and endpoint reuse flags |
| Table 3 | [Other objectives](table3_objectives.csv) | Seven losses or weighting rules on seed 1, including the two reference rows shared with Table 2 |
| Figures 1(b) and 2 | [Batch displacements](calibration_batches.csv) | 32 training batches per candidate, 1,728 rows in total |
| Figure 2 | [Candidate summaries](calibration_candidates.csv) | 54 candidate coefficients, 95th percentiles (q95) and selection decisions |
| Table 4 | [Block displacements](table4_displacements.csv) | Backbone and head q95 values at the selected coefficients |
| §4.4 | [Directional errors](directional_errors.csv) | Door → wall and wall → door error rates, each relative to the ground-truth class in that row |
| Table 5 | [Frequency groups](table5_frequency_groups.csv) | Class counts and mean changes in IoU, precision and recall for four groups |
| Table 6 | [Training cost](table6_step_cost.csv) | Median and q95 step time in seconds and peak allocated GPU memory in GiB |

<details>
<summary><strong>Accuracy runs and controls (Tables 2 and 3)</strong></summary>

In Table 2, `lambda` weights Lovász-Softmax and `mu` weights the pair loss. All variants within a seed share the 16K CE warm-up state and run to 160K updates.

| Objective ID | Training objective or coefficient choice |
| --- | --- |
| `ce`, `ce_lovasz` | CE alone or CE plus Lovász-Softmax |
| `ce_pair_ub` | CE plus the pair loss, calibrated against CE |
| `uniform_ub`, `uniform_same_mu` | Uniform pairs added to CE plus Lovász-Softmax, with separate calibration or the same coefficients as CoRUB |
| `corub_init_only` | Confusion-weighted pairs at the gradient-based initial coefficient |
| `corub_fixed_1_2`, `corub_fixed_1_4` | One half or one quarter of that initial coefficient |
| `corub_ub` | Full CoRUB with update budgeting |

Three fixed-coefficient rows reuse a CoRUB endpoint (`reused_corub_endpoint=1`). Seed 1 selected a quarter of the initial coefficient and seeds 2 and 3 selected half. These rows contribute to their respective means and standard deviations. Each shared endpoint counts as one training run.

Section 4.3 reports one additional **row-uniform** control on seed 1. It preserves each ground-truth class’s total weight and divides it evenly among rivals. This control scored 44.94, compared with 45.38 for CoRUB. The globally uniform control at matched coefficients in Table 2 scored 44.68. The row-uniform control is reported in the paper’s text and has no separate CSV row.

</details>

<details>
<summary><strong>Independent calibration runs (Figures 1b and 2, Table 4)</strong></summary>

**These three runs ended at 16K.** They share seed IDs with Table 2 but have their own model and optimizer states. All three retained their initial pair coefficients at the default limits.

Match the batch and candidate files on `seed`, `stage` and `halvings`. Each stage tests nine coefficients, starting at `halvings=0`. For each candidate, compute q95 by linear interpolation over batches 0–31. Both calibration files express displacement as a fraction of the reference step norm. Table 4 converts those fractions to percentages.

| Stage | Reference comparison | Joint comparison |
| --- | --- | --- |
| `lambda` | CE → CE + Lovász, limit 0.10 | — |
| `mu` | CE + Lovász → full objective, limit 0.05 | CE → full objective, limit 0.10 |

Both blocks must satisfy every applicable limit. The largest passing coefficient is selected. The flags `passes_default` and `selected_default` use 1 for yes and 0 for no. Figure 2 shows the three largest pair coefficients for each seed. Each plotted value is the largest of the four ratios of q95 to its corresponding limit.

</details>

<details>
<summary><strong>Class statistics, qualitative examples and timing (Figure 3, Tables 5 and 6)</strong></summary>

Table 5 groups the 150 ADE20K classes by training pixel frequency. The CSV preserves the paper’s group IDs and averages. These aggregates do not identify which group has the lowest frequency. In the directional error file, negative changes indicate fewer errors with CoRUB.

Figure 3 uses a separate single-scale comparison at 160K. Its ADE20K validation images are `ADE_val_00000637` (chandelier and ceiling), `ADE_val_00000163` (blanket and bed) and `ADE_val_00001399` (ship and boat). The last column tracks false positives and false negatives for the first class in each pair across all valid pixels.

Table 6 measures 20 synchronized training steps after five warm-up steps on eight cached batches. The test used an A100-SXM4-80GB, FP32, batch size 16 and 512 × 512 crops. It covers GPU preprocessing through the AdamW update. The timing test used `mu=1.0` when the pair loss was active. Table 2 lists the coefficients used to train the models evaluated for accuracy.

</details>

## Sources for published scores

- [OffSeg, Table 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Revisiting_Efficient_Semantic_Segmentation_Learning_Offsets_for_Better_Spatial_and_ICCV_2025_paper.pdf#page=6) · Zhang et al., ICCV 2025
- [SegFormer, Table 1(a)](https://arxiv.org/pdf/2105.15203#page=7) · Xie et al., NeurIPS 2021
- [SegNeXt, Table 9](https://arxiv.org/pdf/2209.08575#page=9) · Guo et al., NeurIPS 2022
