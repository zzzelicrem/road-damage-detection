"""Resume the verified Stage 1 GPU workflow from durable completion markers."""
import json
import subprocess
import sys
from pathlib import Path

from train_queue import awake


def run(script,*args):
    subprocess.run([sys.executable,"-u",f"scripts/{script}.py",*args],check=True)


def main():
    status=Path("logs/queue.status")
    if not Path("reports/phase2b_verification.json").exists():
        raise RuntimeError("Complete the dataset safety verification first")
    with awake():
        if not Path("reports/batch_probe.json").exists():
            status.write_text("Probing AMP training batches 8, 12 and 16")
            run("probe_batch")
        if not Path("configs/training.yaml").exists():
            run("train_queue","--plan","configs/smoke.yaml")
            run("plan_training")
        run("train_queue","--plan","configs/training.yaml")


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        Path("logs/queue.status").write_text(f"Stage 1 GPU workflow stopped: {exc}. See logs/queue.err and per-model logs.")
        raise
