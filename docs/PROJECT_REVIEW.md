# Phase 0 project review

**Rebuild the split before benchmarking.** All 38,385 JPEGs decoded and paired with a same-stem label. Across all seven source prefixes, neighboring numeric IDs occur in different splits. The other blocking issue for training is the local five-ID taxonomy. Confirm its provenance before assigning friendly names or filtering boxes.

## Input audit

Read-only root `C:\Users\Mercilezzz\Downloads\RDD_SPLIT`. Each split contains images/*.jpg and labels/*.txt. The files use one whitespace-delimited row per box with integer class and normalized center x, center y, width and height. The audit decoded each JPEG with Pillow, hashed its bytes with SHA-256, checked missing and orphan labels and tested box ranges and dimensions. The full distributions, including the histogram of rows per image, are in [audit.json](../reports/audit.json).

| Measure | Train | Validation | Test |
|---|---:|---:|---:|
| Images / paired labels | 26869 | 5758 | 5758 |
| Empty labels | 8097 | 1837 | 1790 |
| Raw box rows | 46296 | 9741 | 9675 |
| Valid boxes | 46295 | 9741 | 9675 |
| Mean valid boxes per image | 1.72 | 1.69 | 1.68 |

| Local ID (valid boxes) | Train | Validation | Test |
|---|---:|---:|---:|
| 0 | 18201 | 3890 | 3925 |
| 1 | 8386 | 1769 | 1675 |
| 2 | 7526 | 1553 | 1537 |
| 3 | 7554 | 1564 | 1587 |
| 4 | 4628 | 965 | 951 |

The official challenge targets D00 longitudinal crack, D10 transverse crack, D20 alligator crack and D40 pothole. The challenge organizers also describe annotations outside these four categories. The split contains only JPEG/TXT files. Its numeric labels and the inspected local preprocessing notebook supply no ID-to-name mapping. In particular, discarding ID 4 could remove a target class. Obtain the conversion map or match converted coordinates to named original RDD annotations for **all five IDs**, including examples from different sources. Record exceptions and resolve them before conversion. [Challenge organizers](https://crddc2022.sekilab.global/data/)

| Source inferred from filename | Train | Validation | Test |
|---|---:|---:|---:|
| China_Drone | 1675 | 349 | 377 |
| China_MotorBike | 1376 | 296 | 305 |
| Czech | 1962 | 431 | 436 |
| India | 5368 | 1172 | 1166 |
| Japan | 7432 | 1550 | 1524 |
| Norway | 5708 | 1256 | 1197 |
| United_States | 3348 | 704 | 753 |

| Width × height (pixels) | Train | Validation | Test |
|---|---:|---:|---:|
| 512x512 | 3051 | 645 | 682 |
| 600x600 | 9161 | 1934 | 1921 |
| 720x720 | 5368 | 1172 | 1166 |
| 1024x1024 | 111 | 18 | 18 |
| 1080x1080 | 36 | 6 | 6 |
| 540x540 | 86 | 23 | 15 |
| 3650x2044 | 656 | 136 | 131 |
| 3643x2041 | 2032 | 429 | 435 |
| 4040x2035 | 3020 | 691 | 631 |
| 640x640 | 3348 | 704 | 753 |

11,724 empty labels are candidate negatives. A blank file establishes only that the supplied label contains no boxes. Zero orphan or missing labels and zero JPEG decode failures. The sole invalid row is line 4 of train/labels/Japan_001265.txt, ID 2 with width zero. Retain its other three boxes and log the excluded row in Phase 2.

## Duplication and split decision

One exact image pair, both in train, comprises United_States_001623.jpg and United_States_003917.jpg. Their four-box labels differ in coordinates. Quarantine both from the derived set pending annotation review. Zero exact cross-split image matches. Hashing cannot detect re-encodes or adjacent views.

For each source, sorting numeric filename suffixes and comparing consecutive records with gaps of at most one found 7,125 train/val, 7,062 test/train, 1,536 test/val pairs. These are pair counts, not distinct images. IDs indicate sequence proximity but do not establish shared GPS location or drive identity.

Proposed Phase 2 decision for approval: group by verified drive/sequence where available. Otherwise form contiguous source-specific ID blocks, keep blocks intact, and remove immediate boundary neighbors from the derived split until the same gap-one audit finds zero cross-split pairs. Review visual similarity at boundaries to choose a wider gap if needed. Use seed 42 to assign groups toward 70/15/15 while balancing source, target-box counts and empty images. Record group IDs, exclusions and achieved proportions in the manifest. Freeze it for all models. Residual scene overlap will remain uncertain without route metadata.

## Hardware and feasibility

RTX 3050 Laptop, 6,144 MiB VRAM, driver 610.62. C: had 51.2 GiB available. Only Python 3.14 appeared in py -0. Phase 1 needs Python 3.12 and a real CUDA tensor check. No throughput or VRAM estimate has yet been measured.

At 640 pixels, the widest images lose fine crack detail. Preserve aspect ratio and inspect small-crack misses by original dimensions. Decode on demand, disable RAM caching, compare workers 2 and 4 on Windows, and keep the faster setting that fits host memory. Measure total GPU usage as well as PyTorch peak reserved memory through training and validation. Reduce batch first to stay below approximately 5.2 GB. Use identical settings and training examples for both YOLO runs. Prefer external derived storage on C: with hardlinked images and new label files, keeping only configs and the manifest in Git. Never write through a hardlink. Monitor disk before saving per-epoch checkpoints; keep a rolling resumable last checkpoint plus best weights.

## Critical review and proposed additions

Estimates below are planning allowances. All additions await approval.

| Rank | Proposal | Value and effort |
|---|---|---|
| 1 · RECOMMEND | Preregister champion and threshold selection on validation mAP50–95 and validation F1, freeze both before test evaluation. | High, 0.25 h. Prevents test-set tuning. |
| 2 · RECOMMEND | Compare a small stratified sample of original named boxes with the derived labels, including empty frames and the fifth ID. | High, 0.5 h after obtaining provenance. Detects silent semantic errors. |
| 3 · RECOMMEND | Standardize latency reporting with batch one, warm-up, timed region, hardware, median and p95. | High, 0.5 h. Makes demo speed claims reproducible. |
| 4 · RECOMMEND | Measure count error on one manually counted short video and report tracking resets or double counts. | Medium, 0.5 h. Per-frame AP cannot validate unique damage counts. |
| 5 · STRETCH | Bootstrap uncertainty in the YOLO mAP difference by held-out sequence group. | Medium, 1–2 h. Helps interpret small differences; defer beyond core. |

## One-day schedule

Planning estimates in elapsed hours, contingent on prompt approvals and available dependencies. Hour 0–1 audit and decisions; 1–2 environment; 2–4 mapping, regrouping and EDA; 4–5 smoke tests and worker/batch choice; 5–9 YOLOv8s; 9–13 YOLO11s; 13–15 Faster R-CNN; 15–18 unified evaluation and error analysis; 18–19 EigenCAM; 19–21 CPU demo and ONNX; 21–23 report, tests and resume bullets; 23–24 recovery buffer. Training allocation is at most 11 GPU hours including smoke tests, leaving one hour inside the 12-hour training ceiling. If a YOLO run projects above four hours, reduce both runs' epoch count or use the same seeded stratified training fraction **before** launching either. Report actual exposure and the baseline time cap. If mapping or split review overruns, use the buffer and shorten matched training runs. Do not relax the held-out evaluation.

## Phase 2a checkpoint

### Leakage and split design

The current split has verified numeric-neighbor mixing. This audit found **no overall enrichment of visually similar frames** among those neighbors. The 64-bit difference hash compares adjacent columns in a grayscale 9 × 8 thumbnail. Smaller Hamming distances mean more similar coarse image structure. For each cross-split neighbor, the seed-42 control reused its first image and drew a non-neighbor from the second image's split and camera source. Controls were sampled with replacement.

| Pair population | Pairs | P10 | Median | P90 | Mean bits | Within 8 bits |
|---|---:|---:|---:|---:|---:|---:|
| Neighbor IDs | 15,723 | 21 | 29 | 36 | 28.768 | 0.03% |
| Matched random controls | 15,723 | 21 | 29 | 36 | 28.720 | 0.03% |

Six of seven sources have identical neighbor and control medians. US neighbors have median 31 versus 30 for controls. India has a small close-match tail (0.14% versus 0.04%). This warrants caution about individual frames. Global hashes can miss repeated road segments viewed from different positions. GPS, route identity and shared damage instances remain unverified. [Source-level results](../reports/frame_similarity.csv)

Recommend **100 consecutive numeric IDs per camera source**, using integer division of the numeric suffix by 100. An inventory of the 33,986 available gap-one pairs found 663 pairs straddling 50-ID block boundaries (883 occupied blocks), 325 at width 100 (443 blocks), and 160 at width 200 (223 blocks). Width 100 keeps 99.04% of such pairs within blocks while leaving 443 groups for stratification. This is an engineering choice based on the local ID distribution. The hash test cannot estimate route length. In 2b audit the actual assigned boundaries and resolve surviving cross-split neighbor pairs before freezing the manifest.

### Class review

Inspected all 60 panels. Yellow boxes denote the sheet ID and blue boxes give context for other IDs. Confidence describes visual agreement; the search of 194 candidate local documents produced no authoritative numeric conversion map.

| Local ID | Best hypothesis | Confidence | Visible evidence |
|---|---|---|---|
| 0 | D00 longitudinal crack | High | China_MotorBike_001932 shows long fissures following the road. China_Drone_001329 shows a thin lengthwise fissure beside a crossing. Some Japanese boxes are too small to resolve. |
| 1 | D10 transverse crack | High | Norway_005320 and Japan_002661 show thin bands across the lane. China_MotorBike_000235 shows a lateral fissure beside the painted centerline. |
| 2 | D20 alligator or fatigue cracking | High | Japan_010011 shows a branching polygonal network. China_MotorBike_001430 shows a mesh around the white line. Japan_011063 includes broken-up asphalt. |
| 3 | Road-marking deterioration, possibly a combined marking class | High for markings; moderate for deterioration; exact code unresolved | Japan_002840 shows worn zebra stripes. Japan_004750 and Japan_005362 box worn lane paint and crossing markings. Several Indian examples have faint markings with ambiguous boundaries. |
| 4 | D40 pothole or localized pavement loss | Moderate | Japan_006731 and Japan_012191 show discrete dark defects within small boxes. India_000659 has multiple separate localized patches. Shadows, repairs and shallow defects are difficult to distinguish at sheet resolution. |

### Valid boxes by country

| Country | ID 0 | ID 1 | ID 2 | ID 3 | ID 4 |
|---|---:|---:|---:|---:|---:|
| China | 4,104 | 2,359 | 934 | 1,049 | 321 |
| Czech Republic | 988 | 399 | 161 | 0 | 197 |
| India | 1,555 | 68 | 2,021 | 1,372 | 3,187 |
| Japan | 4,049 | 3,979 | 6,198 | 8,284 | 2,243 |
| Norway | 8,570 | 1,730 | 468 | 0 | 461 |
| United States | 6,750 | 3,295 | 834 | 0 | 135 |

All five column totals reconcile with the Phase 0 valid-box counts. ID 4 occurs in all six countries, with 5,430 of 6,544 boxes in India and Japan. ID 3 is absent from three countries and heavily concentrated in Japan. These patterns support investigating ID 3 as the extra marking category and retaining ID 4 as a candidate target. Frequencies alone cannot identify a class. [Country counts](../reports/class_by_country.csv)

### Camera sources and disposition

Recommend holding **China_Drone (2,401 images)** outside the core vehicle-camera split. China_Drone_000917 shows a top-down road and sidewalk and China_Drone_001329 a foreshortening-free overhead crossing. Recommend keeping **China_MotorBike (1,977 images)** with its source identity preserved. China_MotorBike_001932 shows an oblique view along a lane, while China_MotorBike_000235 is a close downward view. This extends vehicle-mounted coverage, with a different framing distribution from a car dashboard. All original sources and labels remain available for the user's decision.

Review each [contact sheet and its seed-42 sample manifest](../reports/figures/class_check/). Phase 2b awaits explicit approval of class handling, camera scope and grouping.

## Phase 2b taxonomy reconciliation

The user verified the original numeric mapping against the training-set category figure in the [RDD2022 paper](https://arxiv.org/abs/2209.08538). Each cell gives local valid boxes / paper boxes, before duplicate removal. Both Chinese camera sources are pooled here.

| Country | Old 0 / D00 | Old 1 / D10 | Old 2 / D20 | Old 4 / D40 |
|---|---:|---:|---:|---:|
| Japan | 4049/4049 | 3979/3979 | 6198/6199 | 2243/2243 |
| India | 1555/1555 | 68/68 | 2021/2021 | 3187/3187 |
| Czech | 988/988 | 399/399 | 161/161 | 197/197 |
| Norway | 8570/8570 | 1730/1730 | 468/468 | 461/461 |
| US | 6750/6750 | 3295/3295 | 834/834 | 135/135 |
| China | 4104/4104 | 2359/2359 | 934/934 | 321/321 |
| Total | 26016/26016 | 11830/11830 | 10616/10617 | 6544/6544 |

Japan_001265 line 4 accounts for the single missing valid D20 box (zero width). Approved target mapping 0→0, 1→1, 2→2, 4→3. Preserve old ID 3 road-marking blur in the sidecar and manifest only.
