# Phase 2a in progress
Workspace C:\Projects\road-damage-detection. Read this first. Original RDD_SPLIT in C:\Users\Mercilezzz\Downloads is read-only. Phase 0 at tag phase-0; docs/PROJECT_REVIEW.md and reports/audit.json hold measured results. Deadline is 20 hours from the user's clarification, Asia/Kolkata. All allocations below are estimates. No training yet.

## Phase 1
No active job. Checkpoint phase-1. Python 3.12.10, torch 2.9.1+cu126, torchvision 0.24.1+cu126, CUDA 12.6. GPU NMS passed on RTX 3050 Laptop (6144 MiB), pip check passed, and requirements.txt contains 78 exact pins. Recreate via scripts/setup_env.ps1 (installs CUDA wheels first). Verify from the workspace with .\.venv\Scripts\python.exe scripts/verify_env.py. Git identity, origin and real push confirmed. Phase 2a authorized. After authorization first command: Get-Content reports/audit.json -Raw | ConvertFrom-Json | Select-Object -ExpandProperty train.

## Phase 2a — separate authorization and review
With seed 42 quantify downscaled-image or perceptual-hash similarity of cross-split neighbor-ID pairs versus random same-country controls; report metric, sample sizes and distributions. Search Downloads and the Kaggle download for data.yaml/classes.txt/README or conversion provenance. Report ID histograms by country. Draw boxes on about 12 random images per ID and save contact sheets under reports/figures/class_check/. Keep all five IDs until user confirms mapping, particularly ID 4. Count China_Drone and China_MotorBike separately and recommend inclusion for vehicle-camera use. Stop for review before 2b.

## Phase 2b — only after confirmation
Pool paired images from all original splits, including empty-label backgrounds. Group by country and contiguous ID blocks, preserving independent source prefixes within countries. Choose block size from the audit. Target 70/15/15 by country and class presence, seed 42, hardlink images (no copies), write separate derived labels. Keep one conflicting duplicate, log the removed image and justification; remove and log only the zero-width box from Japan_001265. Originals untouched. Keep derived data out of version control. Validate labels, produce manifest, full and 5% smoke YAMLs, EDA and imbalance notes. Stop again.

## 20-hour schedule from clarification
Hours 0–1 environment; 1–2.5 Phase 2a and review; 2.5–3.5 Phase 2b; 3.5–4 smoke/worker test; 4–7 YOLOv8s; 7–10 YOLO11s; 10–11.5 Faster R-CNN; 11.5–14 evaluation and galleries; 14–15 CAM; 15–17 ONNX and CPU demo; 17–19 reports/tests; 19–20 reserve. Training allowance 8 h including smoke, below 12 h ceiling. At 640 and AMP use measured smoke throughput to cap both YOLO runs identically before launch. VRAM target ~5.2 GB; max four workers; no RAM cache. Keep phase gates, launch long jobs detached with logs and PID, then end turn. Skip stretch work.

## Current Phase 2a step
Mapping search in Downloads inspected 194 candidate documents and ZIP member paths. No matching class-code evidence; default Kaggle cache/config directories absent. Five ID meanings unresolved. Source totals from audit: China_Drone 2401, China_MotorBike 1977. Recommend holding drone images outside the core vehicle-camera benchmark and retaining motorbike images pending contact-sheet review. User decides before 2b.
Detached command: .\.venv\Scripts\python.exe -u scripts/audit_phase2a.py. PID logs/phase2a.pid. Next command: Get-Content logs/phase2a.out -Tail 5; Get-Content logs/phase2a.err -Tail 5. On completion inspect reports/frame_similarity.csv, reports/class_by_country.csv and reports/figures/class_check/; verify counts against audit.json, view sheets, write Phase 2a findings, commit/push/tag phase-2a and STOP. No training or 2b work.

