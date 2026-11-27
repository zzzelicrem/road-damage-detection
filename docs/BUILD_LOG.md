# Build log

Phase 0 inventory used Get-ChildItem, py -0, nvidia-smi, DriveInfo.AvailableFreeSpace, git status and git remote -v. Workspace initially contained README.md and Git metadata on main at b113842. Origin is https://github.com/zzzelicrem/road-damage-detection.git.

Prepared scripts/audit_dataset.py to decode all images with Pillow, hash original image bytes, pair labels, inspect geometry, and count neighboring frame IDs across splits. Runtime output belongs in logs/audit.out and logs/audit.err.

