# Phase 1 in progress
Workspace C:\Projects\road-damage-detection. Read this first. Original RDD_SPLIT in C:\Users\Mercilezzz\Downloads is read-only. Phase 0 at tag phase-0; docs/PROJECT_REVIEW.md and reports/audit.json hold measured results. Deadline is 20 hours from the user's clarification, Asia/Kolkata. All allocations below are estimates. No training yet.

## Phase 1
Configured Git identity and HTTPS origin on main. Added repo layout and ignores. Install Python 3.12 via winget then create .venv. Setup command from the root: powershell -NoProfile -File scripts/setup_env.ps1. Detached install logs in logs/env.out and logs/env.err, PID in logs/env.pid. Inspect logs before retry. Completion requires pip check, scripts/verify_env.py CUDA and native-ops checks, generated requirements.txt, commit, push and tag phase-1. Stop there.

## Phase 2a — separate authorization and review
With seed 42 quantify downscaled-image or perceptual-hash similarity of cross-split neighbor-ID pairs versus random same-country controls; report metric, sample sizes and distributions. Search Downloads and the Kaggle download for data.yaml/classes.txt/README or conversion provenance. Report ID histograms by country. Draw boxes on about 12 random images per ID and save contact sheets under reports/figures/class_check/. Keep all five IDs until user confirms mapping, particularly ID 4. Count China_Drone and China_MotorBike separately and recommend inclusion for vehicle-camera use. Stop for review before 2b.

## Phase 2b — only after confirmation
Pool paired images from all original splits, including empty-label backgrounds. Group by country and contiguous ID blocks, preserving independent source prefixes within countries. Choose block size from the audit. Target 70/15/15 by country and class presence, seed 42, hardlink images (no copies), write separate derived labels. Keep one conflicting duplicate, log the removed image and justification; remove and log only the zero-width box from Japan_001265. Originals untouched. Keep derived data out of version control. Validate labels, produce manifest, full and 5% smoke YAMLs, EDA and imbalance notes. Stop again.

## 20-hour schedule from clarification
Hours 0–1 environment; 1–2.5 Phase 2a and review; 2.5–3.5 Phase 2b; 3.5–4 smoke/worker test; 4–7 YOLOv8s; 7–10 YOLO11s; 10–11.5 Faster R-CNN; 11.5–14 evaluation and galleries; 14–15 CAM; 15–17 ONNX and CPU demo; 17–19 reports/tests; 19–20 reserve. Training allowance 8 h including smoke, below 12 h ceiling. At 640 and AMP use measured smoke throughput to cap both YOLO runs identically before launch. VRAM target ~5.2 GB; max four workers; no RAM cache. Keep phase gates, launch long jobs detached with logs and PID, then end turn. Skip stretch work.

Python 3.12.10 installed via winget; fresh project .venv verified with python -V. Real main push succeeded using git -c credential.username=zzzelicrem push origin main. Setup launcher below starts the remaining install; first check Get-Content logs/env.out -Tail 5 and logs/env.err. When verified, inspect requirements.txt and finish the Phase 1 checkpoint.
