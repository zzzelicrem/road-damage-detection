"""Estimate the largest shared train fraction fitting measured throughput."""
import json
from pathlib import Path
import pandas as pd
import yaml


def records(name):
    return [json.loads(s) for s in (Path("runs")/name/"telemetry.jsonl").read_text().splitlines()]


def main():
    options={}
    smoke_seconds=json.loads(Path("reports/batch_probe.json").read_text())["seconds"]
    for workers in [2,4]:
        runs=records(f"smoke_v8_w{workers}")
        smoke_seconds+=sum(r["seconds"] for r in runs)
        if max(r["reserved_mib"] for r in runs)*2**20<5.2e9:
            options[workers]=runs[-1]["seconds"]
    if not options:
        raise RuntimeError("Reduce batch and repeat smoke: VRAM budget exceeded")
    workers=min(options,key=options.get)
    cfgfile=Path("configs/yolo.yaml")
    shared=yaml.safe_load(cfgfile.read_text())
    shared["workers"]=workers
    cfgfile.write_text(yaml.safe_dump(shared,sort_keys=False))
    baseline=records("smoke_faster")
    smoke_seconds+=sum(r["seconds"] for r in baseline)
    usable=4.5*3600-smoke_seconds
    smoke_n=len(Path("data/smoke_train.txt").read_text().splitlines())
    manifest=pd.read_csv("data/manifest.csv",keep_default_na=False)
    train=manifest[(manifest.split=="train") & (manifest.derived!="")]
    full_seconds=options[workers]*len(train)/smoke_n
    baseline_budget=usable*.2
    if 8*full_seconds>usable*.4:
        baseline_budget=min(1800,baseline_budget)
    ybudget=(usable-baseline_budget)/2
    # Keep full validation: reserve the measured full-validation upper estimate
    # using a timed smoke phase breakdown when available.
    val_time=records(f"smoke_v8_w{workers}")[-1].get("validation_seconds",0)
    val_count=sum((manifest.split=="val") & (manifest.derived!=""))
    smoke_val=len(Path("data/smoke_val.txt").read_text().splitlines())
    full_seconds=(options[workers]-val_time)*len(train)/smoke_n
    val_per_epoch=val_time*val_count/smoke_val
    fraction=min(1.,max(0.,(ybudget/8/1.15-val_per_epoch)/full_seconds))
    if fraction<=0:
        raise RuntimeError("Full validation alone exceeds budget; revise validation cadence")
    train=train.copy()
    train["background"]=train.old_ids.apply(lambda ids: all(c=="3" for c in ids.split()))
    selected=pd.concat([g.sample(n=max(1,round(fraction*len(g))),random_state=42)
                        for _,g in train.groupby(["source","pothole","background"])])
    data=Path("data").resolve()
    (data/"budget_train.txt").write_text("".join((data/p).as_posix()+"\n" for p in selected.derived))
    cfg=yaml.safe_load((data/"rdd4.yaml").read_text())
    cfg["train"]="budget_train.txt"
    (data/"budget.yaml").write_text(yaml.safe_dump(cfg))
    stages=[]
    for name in ["yolov8s","yolo11s"]:
        stages.append(dict(name=name,script="scripts/train_yolo.py",
                           args=["--model",f"weights/{name}.pt","--data","data/budget.yaml",
                                 "--epochs",8,"--workers",workers,"--resume"]))
    throughput=baseline[-1]["images"]/baseline[-1]["seconds"]
    limit=min(len(selected),int(baseline_budget*throughput/2/1.15))
    if limit>=2:
        stages.append(dict(name="faster",script="scripts/train_faster.py",
                           args=["--data","data/budget.yaml","--epochs",2,"--limit",limit,"--workers",workers]))
    Path("configs/training.yaml").write_text(yaml.safe_dump(dict(stages=stages)))
    decision=dict(smoke_seconds=smoke_seconds,workers=workers,seconds_by_workers=options,
               estimated_full_epoch=full_seconds,yolo_seconds_each=ybudget,train_count=len(selected),
               train_fraction=fraction,baseline_seconds=baseline_budget,baseline_images_per_epoch=limit)
    decision["loss_trends"]={name:[r["loss"] for r in records(name)] for name in ("smoke_v8_w2","smoke_v8_w4","smoke_faster")}
    Path("reports/training_plan.json").write_text(json.dumps(decision,indent=2))
    with Path("docs/BUILD_LOG.md").open("a",encoding="utf8") as f:
        print("\nMeasured GPU plan:",json.dumps(decision),file=f)
    print(decision)


if __name__=="__main__":
    main()
