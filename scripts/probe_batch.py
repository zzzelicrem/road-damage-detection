"""Measure AMP training reservations on both detectors in isolated processes."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def measure(name, batch):
    torch.manual_seed(42)
    net = YOLO(f"weights/{name}.pt").model.cuda().train()
    from ultralytics.cfg import get_cfg
    net.args = get_cfg()
    opt = torch.optim.AdamW(net.parameters())
    scaler = torch.amp.GradScaler("cuda")
    targets = {"img":torch.rand(batch,3,640,640,device="cuda"),
               "batch_idx":torch.arange(batch,device="cuda").repeat_interleave(4),
               "cls":torch.zeros(batch*4,1,device="cuda"),
               "bboxes":torch.tensor([.5,.5,.2,.2],device="cuda").repeat(batch*4,1)}
    try:
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss, _ = net(targets)
            scaler.scale(loss.sum()).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        print("PROBE "+str(torch.cuda.max_memory_reserved()/2**20))
    except torch.OutOfMemoryError:
        print("PROBE OOM")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--batch",type=int)
    args=parser.parse_args()
    if args.model:
        measure(args.model,args.batch)
        return
    start=time.monotonic()
    results={}
    chosen=None
    for batch in (8,12,16):
        peaks=[]
        for model in ("yolov8s","yolo11s"):
            run=subprocess.run([sys.executable,__file__,"--model",model,"--batch",str(batch)],
                               capture_output=True,text=True)
            if run.returncode:
                raise RuntimeError(run.stderr[-4000:])
            value=next(x.split()[1] for x in run.stdout.splitlines() if x.startswith("PROBE "))
            results[f"{model}:{batch}"]=value
            if value=="OOM":
                break
            peaks.append(float(value))
        if value=="OOM":
            break
        if max(peaks)*2**20 < 5.2e9:
            chosen=batch
    cfgpath=Path("configs/yolo.yaml")
    cfg=yaml.safe_load(cfgpath.read_text())
    cfg["batch"]=chosen or 4
    cfgpath.write_text(yaml.safe_dump(cfg,sort_keys=False))
    Path("reports/batch_probe.json").write_text(json.dumps(dict(results=results,batch=cfg["batch"],
        seconds=time.monotonic()-start,cap_bytes=5200000000),indent=2))


if __name__=="__main__":
    main()
