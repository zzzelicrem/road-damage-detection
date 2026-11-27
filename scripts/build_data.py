"""Build the derived four-class dataset from the immutable audited input."""
import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path.home() / "Downloads/RDD_SPLIT"
DATA = Path("data").resolve()
DEST = DATA / "rdd4"
FIG = Path("reports/figures")
NAMES = ["D00", "D10", "D20", "D40"]
SPLITS = ["train", "val", "test"]


def assign(rows, rng):
    """Balance image and D40-positive image counts within each source."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["source"]][row["block"]].append(row)
    for source, blocks in groups.items():
        items = list(blocks.values())
        rng.shuffle(items)
        items.sort(key=len, reverse=True)
        loads = np.zeros((3, 2))
        totals = np.array([sum(map(len, items)), sum(r["pothole"] for b in items for r in b)])
        goals = np.outer([.7, .15, .15], totals)
        for block in items:
            size = np.array([len(block), sum(r["pothole"] for r in block)])
            costs = (((loads + size - goals)**2 - (loads-goals)**2) / np.maximum(goals, 1)).sum(axis=1)
            idx = 0 if source == "China_Drone" else int(costs.argmin())
            loads[idx] += size
            for row in block:
                row["split"] = SPLITS[idx]


def main():
    rng = random.Random(42)
    rows, omitted = [], []
    seen = set()
    valid = Counter()
    zero = []
    for path in sorted(ROOT.glob("*/images/*.jpg")):
        name = path.stem
        assert name not in seen, name
        seen.add(name)
        source, number = name.rsplit("_", 1)
        old, boxes = [], []
        label = path.parent.parent / "labels" / (name + ".txt")
        for i, line in enumerate(label.read_text().splitlines(), 1):
            if not line.strip():
                continue
            token, *coords = line.split()
            c = int(token)
            x, y, w, h = map(float, coords)
            old.append(c)
            if name == "Japan_001265" and i == 4 and w == 0:
                zero.append(name)
                continue
            assert c in range(5) and w > 0 and h > 0 and min(x-w/2,y-h/2,1-x-w/2,1-y-h/2) >= -1e-5, (name,line)
            valid[c] += 1
            if c == 3:
                omitted.append([name,i,line])
            else:
                boxes.append(" ".join([str(3 if c == 4 else c), *coords]))
        rows.append(dict(name=name, original=path.relative_to(ROOT).as_posix(), source=source,
                         block=int(number)//100, old_ids=" ".join(map(str,old)), pothole=4 in old,
                         boxes=boxes, split="", reason="", derived=""))
    assert valid == {0:26016,1:11830,2:10616,3:10705,4:6544}, valid
    assert len(rows)==38385 and zero==["Japan_001265"]
    duplicate = next(r for r in rows if r["name"]=="United_States_003917")
    duplicate["reason"]="duplicate of United_States_001623"
    assign([r for r in rows if not r["reason"]], rng)
    def background():
        return {s: dict(images=len(group),empty=sum(not r["boxes"] for r in group))
                for s in SPLITS for group in [[r for r in rows if r["split"]==s and not r["reason"]]]}
    before = background()
    negatives = [r for r in rows if r["split"]=="train" and not r["boxes"]]
    keep = (before["train"]["images"]-len(negatives))//4
    for r in rng.sample(negatives,max(0,len(negatives)-keep)):
        r["reason"]="train background cap"
    after = background()
    lists = defaultdict(list)
    counts = defaultdict(Counter)
    by_source = defaultdict(Counter)
    sizes = []
    logical = resized = hardlinked = 0
    resized_shapes = Counter()
    for r in rows:
        if r["reason"]:
            continue
        src = ROOT / r["original"]
        s = r["split"]
        dst = DEST / s / "images" / src.name
        label = DEST / s / "labels" / (src.stem+".txt")
        dst.parent.mkdir(exist_ok=True,parents=True)
        label.parent.mkdir(exist_ok=True,parents=True)
        with Image.open(src) as im:
            if max(im.size)>1280:
                resized_shapes[str(im.size)]+=1
                assert not dst.exists() or not os.path.samefile(src,dst)
                im.thumbnail((1280,1280),Image.Resampling.LANCZOS)
                im.save(dst,quality=95)
                resized += dst.stat().st_size
            else:
                if not dst.exists():
                    os.link(src,dst)
                assert os.path.samefile(src,dst)
                hardlinked += 1
        label.write_text("".join(b+"\n" for b in r["boxes"]))
        logical += dst.stat().st_size+label.stat().st_size
        r["derived"]=dst.relative_to(DATA).as_posix()
        lists[s].append(r)
        for box in label.read_text().splitlines():
            c,x,y,w,h=box.split()
            assert 0<=int(c)<4 and all(0<=float(v)<=1 for v in (x,y,w,h))
            counts[s][NAMES[int(c)]]+=1
            by_source[r["source"]][NAMES[int(c)]]+=1
            sizes.append(float(w)*float(h))
    for smoke in (False,True):
        config=dict(path=DATA.as_posix(),names=NAMES)
        for s in SPLITS:
            pool=lists[s]
            if smoke:
                strata=defaultdict(list)
                for r in pool:
                    strata[r["source"],r["pothole"],bool(r["boxes"])].append(r)
                subset=[r for group in strata.values() for r in rng.sample(group,max(1,round(.05*len(group))))]
                file=DATA / f"smoke_{s}.txt"
                file.write_text("".join((DATA/r["derived"]).as_posix()+"\n" for r in subset))
                config[s]=file.name
            else:
                config[s]=f"rdd4/{s}/images"
        (DATA/("smoke.yaml" if smoke else "rdd4.yaml")).write_text(yaml.safe_dump(config))
    cols=[k for k in rows[0] if k!="boxes"]
    with (DATA/"manifest.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,cols,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (DATA/"excluded_markings.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["image","line","old_yolo_row"])
        writer.writerows(omitted)
    assigned={r["name"]:r["split"] for r in rows if r["derived"]}
    assert all(s=="train" for n,s in assigned.items() if n.startswith("China_Drone"))
    cross=0
    for n,s in assigned.items():
        source,num=n.rsplit("_",1)
        other=assigned.get(f"{source}_{int(num)+1:0{len(num)}d}")
        cross+=other is not None and other!=s
    for title,table in [("split",counts),("source",by_source)]:
        ax=pd.DataFrame(table).T.fillna(0)[NAMES].plot.bar(figsize=(9,5))
        ax.set_ylabel("Valid boxes")
        plt.tight_layout()
        plt.savefig(FIG/f"class_counts_by_{title}.png")
        plt.close()
    plt.hist(np.log10(sizes),bins=50)
    plt.xlabel("log10 normalized box area")
    plt.ylabel("Boxes")
    plt.tight_layout()
    plt.savefig(FIG/"box_area.png")
    plt.close()
    report=dict(before=before,after=after,classes=counts,by_source=by_source,cross_neighbors=cross,
                hardlinks=hardlinked,resized_shapes=resized_shapes,logical_bytes=logical,
                resized_bytes=resized,removed_image=duplicate["name"],removed_zero_width=zero)
    Path("reports/phase2b.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
