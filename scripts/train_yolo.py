"""YOLO trainer with epoch timing, finite-loss checks and a resumable last.pt."""
import argparse
import json
import time
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="data/rdd4.yaml")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    folder = Path("runs").resolve() / args.name
    last = folder / "weights/last.pt"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    resume = args.resume and last.exists()
    detector = YOLO(str(last) if resume else args.model)
    started = 0.
    def begin(trainer):
        nonlocal started
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
    train_end = 0.
    def mark_train_end(trainer):
        nonlocal train_end
        train_end = time.monotonic()
    completed_epochs = set()
    def finish(trainer):
        if len(completed_epochs) and trainer.epoch in completed_epochs:
            return
        completed_epochs.add(trainer.epoch)
        losses = trainer.tloss.detach().cpu()
        if not torch.isfinite(losses).all():
            raise RuntimeError("Nonfinite training loss")
        with (folder/"telemetry.jsonl").open("a") as f:
            print(json.dumps(dict(epoch=trainer.epoch+1,seconds=time.monotonic()-started,
                                  validation_seconds=time.monotonic()-train_end,
                                  reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                                  loss=losses.tolist())), file=f)
    detector.add_callback("on_train_epoch_start", begin)
    detector.add_callback("on_train_epoch_end", mark_train_end)
    detector.add_callback("on_fit_epoch_end", finish)
    config = yaml.safe_load(Path("configs/yolo.yaml").read_text())
    config["workers"] = args.workers
    detector.train(**config,data=str(Path(args.data).resolve()),epochs=args.epochs,
                   project=str(folder.parent),name=args.name,exist_ok=True,device=0,
                   resume=resume,save=True,plots=False)


if __name__ == "__main__":
    main()
