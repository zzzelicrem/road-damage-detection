"""Train COCO-initialized Faster R-CNN on the shared YOLO labels."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import pil_to_tensor


def model(pretrained=False):
    net = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None,
                                            min_size=640, max_size=640)
    if pretrained:
        net.load_state_dict(torch.load("weights/fasterrcnn.pth", map_location="cpu", weights_only=True))
    net.roi_heads.box_predictor = FastRCNNPredictor(net.roi_heads.box_predictor.cls_score.in_features, 5)
    return net


class RoadImages(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        with Image.open(path) as im:
            tensor = pil_to_tensor(im.convert("RGB")).float().div_(255)
        _, h, w = tensor.shape
        boxes, labels = [], []
        for line in (path.parent.parent/"labels"/path.with_suffix(".txt").name).read_text().splitlines():
            c,x,y,bw,bh = map(float,line.split())
            boxes.append([w*(x-bw/2),h*(y-bh/2),w*(x+bw/2),h*(y+bh/2)])
            labels.append(int(c)+1)
        return tensor, dict(boxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),
                            labels=torch.tensor(labels,dtype=torch.int64))


def collate(batch):
    return tuple(zip(*batch))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", required=True,type=int)
    p.add_argument("--limit",type=int)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    seed=42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg=yaml.safe_load(Path(args.data).read_text())
    src=Path(cfg["path"])/cfg["train"]
    paths=sorted(src.glob("*.jpg")) if src.is_dir() else list(map(Path,src.read_text().splitlines()))
    random.Random(seed).shuffle(paths)
    dataset=RoadImages(paths[:args.limit])
    dest=Path("runs")/args.name
    dest.mkdir(parents=True,exist_ok=True)
    last=dest/"last.pt"
    net=model(not last.exists()).cuda()
    opt=torch.optim.SGD(net.parameters(),lr=.002,momentum=.9,weight_decay=.0005)
    scaler=torch.amp.GradScaler("cuda")
    start=0
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start=ck["epoch"]
    for epoch in range(start,args.epochs):
        gen=torch.Generator().manual_seed(seed+epoch)
        loader=torch.utils.data.DataLoader(dataset,batch_size=2,shuffle=True,generator=gen,
                                           collate_fn=collate,num_workers=args.workers)
        tic=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        losses=[]
        net.train()
        for images,targets in loader:
            inputs=[im.cuda() for im in images]
            targets=[{k:v.cuda() for k,v in t.items()} for t in targets]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss=sum(net(inputs,targets).values())
            value=loss.item()
            if not math.isfinite(value):
                raise ValueError("Nonfinite loss")
            losses.append(value)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.save(dict(epoch=epoch+1,model=net.state_dict(),optimizer=opt.state_dict(),
                        scaler=scaler.state_dict()),dest/"last.tmp")
        (dest/"last.tmp").replace(last)
        record=dict(epoch=epoch+1,seconds=time.monotonic()-tic,images=len(dataset),
                    loss=float(np.mean(losses)),reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        print(json.dumps(record),flush=True)
        with (dest/"telemetry.jsonl").open("a") as f:
            print(json.dumps(record),file=f)


if __name__=="__main__":
    main()
