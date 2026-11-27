# Active plan: two stages, approximately 10 hours remaining at latest user update

This section supersedes historical phase gates and the 20-hour schedule below. No job running. Phase 2a is committed/pushed/tagged. Stage 1 starts at 2b. Mapping confirmed. Next command: .\.venv\Scripts\python.exe scripts/build_data.py. Use source-specific 100-ID blocks, seed 42, non-drone 70/15/15 stratified by source and pothole presence; drones train only. Retain old 0/1/2, map 4 to 3, sidecar old 3. Remove US 003917 and zero-width box, resize long sides above 1280 at JPEG quality 95, hardlink remaining images, cap train backgrounds at 20%.

1. Build approved derived data, cleanup, grouped split, Norway resize, background cap, YAMLs, manifest and EDA; tag phase-2b. Originals read-only. Drone excluded from val/test.
2. Run two-epoch YOLOv8s smoke on 5% subset, measure workers 2 vs 4, epoch time and peak VRAM. Smoke Faster R-CNN. Check finite losses and trend.
3. Total GPU training budget 4.5 h including smoke. Target 40/40/20, about eight epochs or more per YOLO. Cut Faster R-CNN to 30 min or skip, then reduce seeded stratified train fraction identically for both YOLO models. Measure and log actual smoke data.
4. Launch one detached PowerShell + Python sequential queue with per-epoch resume, skip completed stages, continue after model failures, per-model logs, logs/queue.status and temporary SetThreadExecutionState sleep prevention. No polling. If sandbox blocks launch, give manual launch and resume commands.
5. While queue runs, CPU-test Phase 4–7 code with smoke checkpoints: unified evaluator with source metrics, CAM, app, README/REPORT skeletons, pytest and run.ps1. No competing GPU jobs. Commit/push each piece. Tag stage-1, give monitor/resume commands, ETA and verification checklist and stop.
6. Only on "continue stage 2" after training, run evaluation, galleries, champion selection, CAM, ONNX and CPU latency, demo test, results documentation and measured resume bullets. Commit/push/tag phases 4–7 and deliver combined checkpoint.

Within stages act autonomously. Escalate only for failed label/integrity checks, unavailable CUDA, class definition decisions or changes to original data. No dataset/secrets in Git. Update STATE and BUILD_LOG, commit and push after meaningful steps; checkpoint and stop if usage runs low. No long-job polling or large outputs.

## Historical checkpoints
# Phase 2a complete
Workspace C:\Projects\road-damage-detection. Read this first. Original RDD_SPLIT in C:\Users\Mercilezzz\Downloads is read-only. Phase 0 at tag phase-0; docs/PROJECT_REVIEW.md and reports/audit.json hold measured results. Deadline is 20 hours from the user's clarification, Asia/Kolkata. All allocations below are estimates. No training yet.

## Phase 1
No active job. Checkpoint phase-1. Python 3.12.10, torch 2.9.1+cu126, torchvision 0.24.1+cu126, CUDA 12.6. GPU NMS passed on RTX 3050 Laptop (6144 MiB), pip check passed, and requirements.txt contains 78 exact pins. Recreate via scripts/setup_env.ps1 (installs CUDA wheels first). Verify from the workspace with .\.venv\Scripts\python.exe scripts/verify_env.py. Git identity, origin and real push confirmed. Phase 2a authorized. After authorization first command: Get-Content reports/audit.json -Raw | ConvertFrom-Json | Select-Object -ExpandProperty train.

## Phase 2a — separate authorization and review
With seed 42 quantify downscaled-image or perceptual-hash similarity of cross-split neighbor-ID pairs versus random same-country controls; report metric, sample sizes and distributions. Search Downloads and the Kaggle download for data.yaml/classes.txt/README or conversion provenance. Report ID histograms by country. Draw boxes on about 12 random images per ID and save contact sheets under reports/figures/class_check/. Keep all five IDs until user confirms mapping, particularly ID 4. Count China_Drone and China_MotorBike separately and recommend inclusion for vehicle-camera use. Stop for review before 2b.

## Phase 2b — only after confirmation
Pool paired images from all original splits, including empty-label backgrounds. Group by country and contiguous ID blocks, preserving independent source prefixes within countries. Choose block size from the audit. Target 70/15/15 by country and class presence, seed 42, hardlink images (no copies), write separate derived labels. Keep one conflicting duplicate, log the removed image and justification; remove and log only the zero-width box from Japan_001265. Originals untouched. Keep derived data out of version control. Validate labels, produce manifest, full and 5% smoke YAMLs, EDA and imbalance notes. Stop again.

## 20-hour schedule from clarification
Hours 0–1 environment; 1–2.5 Phase 2a and review; 2.5–3.5 Phase 2b; 3.5–4 smoke/worker test; 4–7 YOLOv8s; 7–10 YOLO11s; 10–11.5 Faster R-CNN; 11.5–14 evaluation and galleries; 14–15 CAM; 15–17 ONNX and CPU demo; 17–19 reports/tests; 19–20 reserve. Training allowance 8 h including smoke, below 12 h ceiling. At 640 and AMP use measured smoke throughput to cap both YOLO runs identically before launch. VRAM target ~5.2 GB; max four workers; no RAM cache. Keep phase gates, launch long jobs detached with logs and PID, then end turn. Skip stretch work.

## Checkpoint phase-2a
Detached audit finished. No job running. Full review in docs/PROJECT_REVIEW.md, numeric results in reports/frame_similarity.csv and reports/class_by_country.csv, sheets id_0.jpg through id_4.jpg and samples.json in reports/figures/class_check/. Median hashes 29 vs 29 bits; no overall visual enrichment. Proposed 100-ID blocks per source (325 boundary pairs among 33,986), keep motorbike and hold drone outside core. Visual hypotheses: 0 longitudinal, 1 transverse, 2 alligator, 3 marking deterioration, 4 pothole. No authoritative conversion map. All five IDs and all sources untouched. No Phase 2b work started. Wait for user decision on IDs, camera sources and grouping. After approval first command: Get-Content docs/STATE.md. Apply approved decisions only.




## Latest Stage 1 recovery point (supersedes older status)
Taxonomy reconciliation committed/pushed in 4466b1d. Raw label inventory passed the five class total assertions and the single Japan zero-width exception. Initial sandbox build hit WinError 5 on the first external hardlink. Approved detached builder PID 23688 uses scripts/build_data.py, logs/build_data.out and logs/build_data.err. First command on resume: Get-Content logs/build_data.err -Tail 8; Get-Content logs/build_data.out -Tail 1; Test-Path reports/phase2b.json. Do not rerun an active job. Three official pretrained weights downloaded under ignored weights/. No training started.

Once build completes, verify file and manifest counts, train background cap, source/block boundaries, hardlinks/resizes, labels and empty shares; report actual numbers, disk and EDA, update both docs, commit/push/tag phase-2b. Then launch smoke plan with powershell -File scripts/start_queue.ps1 -Plan configs/smoke.yaml. Current train_yolo.py, train_faster.py, train_queue.py and plan_training.py are prepared and syntax checked only. Before full launch check losses and total VRAM, elapsed training budget, validate timing and 8-epoch fraction, record plan and complete steps D–F in the active two-stage plan. Stage 2 still requires user trigger.

## Stage 2 addition — Colab delivery
Begin only after training finishes and the user says "continue stage 2". Defer all Colab implementation, dependency installation and testing until then.
- notebooks/demo_colab.ipynb clones the GitHub repository, installs requirements-colab.txt using the Colab-provided torch stack (omit Windows +cu126 wheel pins), downloads champion weights from a named GitHub release, and displays sample-image detections and EigenCAM heatmaps.
- Add an Open in Colab badge linking to the demo notebook in README. Give the user exact release creation and weight-upload commands using the selected champion file, tag and asset name. Match the notebook URL to that release asset.
- notebooks/train_colab.ipynb is a thin fallback: clone the repo, mount Drive, copy the zipped dataset to /content, extract it locally and invoke scripts/train_yolo.py using the same training config. Keep all training logic in the shared script.
- CPU dry-run feasible notebook paths and report which cells were exercised. Avoid launching training in a dry run.

## Phase 2b final verification
Independent verifier read 32,329 JPEG tails and all final labels; 0 missing FFD9 markers, 0 repairs. No write to any original JPEG or label. 26,332 hardlinks and 5,997 resized images. Image+label logical bytes 3,810,478,838; unique derived payload 1,835,677,728 bytes (excludes filesystem overhead and metadata files). No repeated image names, overlapping source/block assignments, or held-out drone images. 122 surviving neighboring cross-split pairs. Valid box counts D00/D10/D20/D40: train 18614/8676/7518/4641; val 3716/1593/1538/916; test 3683/1560/1560/987. Empty shares: train 4296/21481 after cap, val 2190/5494, test 2077/5354. See reports/phase2b.json and reports/phase2b_verification.json. Next command: powershell -File scripts/start_queue.ps1 (default workflow probes both YOLO models, runs smokes, plans budget, then trains all models). Do not launch a second queue. Latest remaining-time field was blank; keep explicit 4.5 GPU-hour budget. Actual completion ETA depends on probes and smoke timing.
Detached Stage 1 GPU workflow launched 20:35 IST, PID 25920. Check Get-Content logs/queue.status; resume via powershell -File scripts/start_queue.ps1. reports/batch_probe.json and reports/training_plan.json are created after measurement; initially reserve 4.5 GPU hours, nominal end 01:05 IST next day plus startup and I/O. Stage 2 requires user trigger.
## Stage 1 implementation notes
Corrected the launcher's empty argument list and closed its idle interpreter. Actual detached GPU workflow PID 17920. logs/queue.status confirmed the batch-probe entry point. scripts/evaluate.py accepts --weights, --kind yolo/faster, --split, --device, --out and optional --limit. Validate first, then pass the frozen --threshold for test. scripts/error_analysis.py consumes the output folder; scripts/compare.py aggregates model summaries. Three CPU regression tests passed. Smoke checkpoints still needed for end-to-end verification.
