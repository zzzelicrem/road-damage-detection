# Build log

Phase 0 inventory used Get-ChildItem, py -0, nvidia-smi, DriveInfo.AvailableFreeSpace, git status and git remote -v. Workspace initially contained README.md and Git metadata on main at b113842. Origin is https://github.com/zzzelicrem/road-damage-detection.git.

Prepared scripts/audit_dataset.py to decode all images with Pillow, hash original image bytes, pair labels, inspect geometry, and count neighboring frame IDs across splits. Runtime output belongs in logs/audit.out and logs/audit.err.


Completed detached audit (PID 20652); logs/audit.out ended with Complete: reports/audit.json. Read aggregate JSON, inspected Japan_001265 and both duplicate label files, checked the adjacent preprocessing notebook for mapping and compared the official challenge taxonomy. Wrote docs/PROJECT_REVIEW.md. No dataset writes. Phase 0 checkpoint uses tag phase-0.

Phase 1: py -0p found only 3.14. winget install Python.Python.3.12 initiated. Verified Git user.name and user.email and origin; added project layout, ignore rules, and user's 20-hour plan and Phase 2a/2b gates.

Created .venv with py -3.12 -m venv .venv (Python 3.12.10). Confirmed ignore patterns. Default HTTPS push lacked a username; using the registered Credential Manager username succeeded (0e7496f). Selected official cu126 torch 2.9.1 / torchvision 0.24.1.

Phase 1 checkpoint: scripts/setup_env.ps1 finished. pip check reported no broken requirements. scripts/verify_env.py imported the requested stack and passed CUDA NMS on RTX 3050 Laptop, 6144 MiB. PyTorch 2.9.1+cu126 and torchvision 0.24.1+cu126 on Python 3.12.10. Checked all 78 requirements.txt entries have exact pins. No active install or training. Next gate is Phase 2a.

Phase 2a: searched local Downloads mapping documents and ZIP member names; 194 candidate documents, no matching taxonomy evidence. No default Kaggle cache found. Prepared scripts/audit_phase2a.py for all neighbor pairs vs seed-42 same-source/split controls, valid-box histograms and 12 example images per ID. Runtime images are decoded individually.

Phase 2a complete. Detached scripts/audit_phase2a.py finished. Read frame_similarity.csv and class_by_country.csv, reconciled each ID total with audit.json, verified 12 distinct samples per sheet, and visually inspected id_0.jpg through id_4.jpg. Read-only filename inventory compared widths 50/100/200. Documented interpretations and pending decisions in PROJECT_REVIEW.md. No label edits, exclusions or split assignments.

Recorded superseding ten-hour, two-stage plan. Checked Phase 2a state: no confirmed class remap or exact Phase 2b specification. Paused before data changes per class-definition gate.
Stage 1 resumed with user-confirmed taxonomy. Reconciled local counts against supplied paper counts. Disk free 43,678,658,560 bytes. Only one known invalid box. New budget 4.5 GPU hours.
Prepared reproducible builder, deterministic group assignment, cap, sidecar, manifests, figures and verification. Inventory assertions passed before first hardlink was blocked. Authorized recovery launched detached (PID 23688). Official pretrained detector downloads succeeded. Prepared training and smoke orchestration; syntax check passed, runtime tests pending.
Recorded deferred Stage 2 Colab demo and training fallback, release instructions, badge and CPU dry-run scope. Planning only.
Phase 2b verified with scripts/verify_data.py. All 32,329 retained labels paired and validated, manifest and grouped assignment checked, 0 JPEG repairs. Privacy of originals preserved by read-only inspection. Before/after counts and image bytes in reports/phase2b*.json.
Launched sequential GPU probe/smoke/plan/train workflow. Test candidates 8/12/16 at 640 AMP on both model graphs, select using 5.2 billion bytes reserved. One queue; logs and completion markers retained.
Corrected launcher and verified active probe stage at PID 17920. Implemented shared confidence-ordered matching at IoU 0.50–0.95, source metrics, validation threshold, PR plots, confusion and TP/FP/FN galleries. Three CPU tests passed.
