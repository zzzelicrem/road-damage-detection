"""Score detector outputs with shared class-aware, score-ordered IoU matching."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class
from train_faster import RoadImages, model

NAMES=["D00","D10","D20","D40"]


def match(boxes,labels,gt,classes):
    ious=box_iou(boxes,gt)
    correct=np.zeros((len(boxes),10),bool)
    for column,threshold in enumerate(np.linspace(.5,.95,10)):
        used=set()
        for i,c in enumerate(labels):
            candidates=[j for j in range(len(gt)) if classes[j]==c and j not in used]
            if candidates:
                j=max(candidates,key=lambda k:ious[i,k].item())
                if ious[i,j]>=threshold:
                    correct[i,column]=True
                    used.add(j)
    return correct


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--kind",choices=["yolo","faster"],default="yolo")
    parser.add_argument("--split",choices=["val","test"],default="val")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--threshold",type=float)
    args=parser.parse_args()
    if args.split=="test" and args.threshold is None:
        parser.error("Supply the validation-selected --threshold for test")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.kind=="yolo":
        detector=YOLO(args.weights)
        net=detector.model
    else:
        net=model()
        net.load_state_dict(torch.load(args.weights,map_location="cpu",weights_only=True)["model"])
        net.to(args.device).eval()
        net.roi_heads.score_thresh=.001
    paths=sorted(Path("data/rdd4",args.split,"images").glob("*.jpg"))[:args.limit]
    ds=RoadImages(paths)
    records=[]
    with torch.inference_mode():
        for idx,path in enumerate(paths):
            tensor,t=ds[idx]
            tic=time.perf_counter()
            if args.kind=="yolo":
                pred=detector.predict(path,device=args.device,conf=.001,max_det=100,verbose=False)[0].boxes.cpu()
                b,c,s=pred.xyxy,pred.cls.long(),pred.conf
            else:
                pred=net([tensor.to(args.device)])[0]
                b,c,s=pred["boxes"].cpu(),pred["labels"].cpu()-1,pred["scores"].cpu()
            duration=time.perf_counter()-tic
            order=s.argsort(descending=True)
            b,c,s=b[order],c[order],s[order]
            g=t["labels"]-1
            correct=match(b,c,t["boxes"],g)
            records.append(dict(image=str(path),source=path.stem.rsplit("_",1)[0],boxes=b.tolist(),
                                labels=c.tolist(),scores=s.tolist(),gt=t["boxes"].tolist(),
                                classes=g.tolist(),tp=correct.tolist(),seconds=duration))
    (args.out/"predictions.json").write_text(json.dumps(records))
    rows=[]
    threshold=args.threshold
    for src in ["All",*sorted({r["source"] for r in records})]:
        group=[r for r in records if src=="All" or r["source"]==src]
        stack=lambda key:np.concatenate([np.array(r[key]) for r in group])
        gt=stack("classes")
        if not gt.size:
            continue
        truth=np.concatenate([np.array(r["tp"],bool).reshape(-1,10) for r in group])
        s,c=stack("scores"),stack("labels")
        out=ap_per_class(truth,s,c,gt,plot=src=="All",save_dir=args.out,names=dict(enumerate(NAMES)))
        ap,ids,pc,rc,fc,x=out[5:11]
        if threshold is None:
            threshold=float(x[np.argmax(fc.mean(axis=0))])
        for i,cls in enumerate(ids):
            rows.append(dict(source=src,images=len(group),category=NAMES[cls],AP50=ap[i,0],
                             AP50_95=ap[i].mean(),precision=np.interp(threshold,x,pc[i]),
                             recall=np.interp(threshold,x,rc[i]),threshold=threshold))
    table=pd.DataFrame(rows)
    table.to_csv(args.out/"metrics.csv",index=False)
    summary=dict(parameters=sum(p.numel() for p in net.parameters()),weight_bytes=args.weights.stat().st_size,
                 images=len(paths),threshold=threshold)
    if rows:
        summary.update(table[table.source=="All"][["AP50","AP50_95"]].mean().to_dict())
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
