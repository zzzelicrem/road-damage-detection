"""Build thresholded confusion counts and ranked class-specific galleries."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.ops import box_iou

NAMES=["D00","D10","D20","D40","background"]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    threshold=json.loads((args.folder/"summary.json").read_text())["threshold"]
    records=json.loads((args.folder/"predictions.json").read_text())
    matrix=np.zeros((5,5),int)
    groups=defaultdict(list)
    for r in records:
        truth=torch.tensor(r["gt"]).reshape(-1,4)
        boxes=torch.tensor(r["boxes"]).reshape(-1,4)
        ious=box_iou(boxes,truth)
        used=set()
        for i,(c,s) in enumerate(zip(r["labels"],r["scores"])):
            if s<threshold:
                continue
            candidates=[j for j in range(len(truth)) if j not in used and ious[i,j]>=.5]
            j=max(candidates,key=lambda j:ious[i,j]) if candidates else None
            actual=4 if j is None else r["classes"][j]
            matrix[actual,c]+=1
            if j is not None:
                used.add(j)
            typ="TP" if actual==c else "FP"
            groups[c,typ].append((s,r["image"],r["boxes"][i]))
            if actual!=c and j is not None:
                groups[actual,"FN"].append((float(ious[i,j]),r["image"],r["gt"][j]))
        for j,c in enumerate(r["classes"]):
            if j not in used:
                matrix[c,4]+=1
                overlap=max((float(ious[i,j]) for i,s in enumerate(r["scores"]) if s>=threshold),default=0)
                groups[c,"FN"].append((overlap,r["image"],r["gt"][j]))
    fig,ax=plt.subplots()
    ax.imshow(matrix,cmap="Blues")
    ax.set(xticks=range(5),yticks=range(5),xticklabels=NAMES,yticklabels=NAMES,xlabel="Predicted",ylabel="Actual")
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,str(matrix[i,j]),ha="center",va="center")
    fig.tight_layout()
    fig.savefig(args.folder/"confusion.png")
    plt.close(fig)
    for (cls,typ),items in groups.items():
        ordered=sorted(items)
        samples=ordered[:3]+ordered[-3:]
        sheet=Image.new("RGB",(960,440))
        draw=ImageDraw.Draw(sheet)
        for i,(score,file,box) in enumerate(samples):
            with Image.open(file) as src:
                tile=src.convert("RGB")
            ImageDraw.Draw(tile).rectangle(box,outline="yellow",width=4)
            tile.thumbnail((320,190))
            x,y=(i%3)*320,(i//3)*220
            sheet.paste(tile,(x,y))
            draw.text((x,y+190),f"{Path(file).stem} {score:.2f}",fill="white")
        sheet.save(args.folder/f"{NAMES[cls]}_{typ}.jpg")


if __name__=="__main__":
    main()
