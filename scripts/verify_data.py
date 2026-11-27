"""Audit every final image and box before handing paths to Ultralytics."""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image


def main():
    data = Path("data")
    origin = Path.home() / "Downloads/RDD_SPLIT"
    report = json.loads(Path("reports/phase2b.json").read_text())
    with (data/"manifest.csv").open() as f:
        manifest = {r["derived"]:r for r in csv.DictReader(f) if r["derived"]}
    seen, blocks, repaired = set(), {}, []
    total = private = 0
    for split in ("train","val","test"):
        base = data/"rdd4"/split
        files = list((base/"images").glob("*.jpg"))
        labels = {p.stem for p in (base/"labels").glob("*.txt")}
        assert labels == {p.stem for p in files}
        counts = Counter()
        empty = 0
        for p in files:
            r = manifest.pop(p.relative_to(data).as_posix())
            assert r["split"] == split and p.stem not in seen
            seen.add(p.stem)
            assert blocks.setdefault((r["source"],r["block"]),split)==split
            assert r["source"]!="China_Drone" or split=="train"
            src = origin/r["original"]
            with p.open("rb") as f:
                f.seek(-2,2)
                eoi = f.read()==b"\xff\xd9"
            if not eoi:
                before = hashlib.sha256(src.read_bytes()).digest()
                tmp = p.with_suffix(".repair.tmp")
                with Image.open(p) as im:
                    im.convert("RGB").save(tmp,format="JPEG",quality=95)
                assert tmp.read_bytes().endswith(b"\xff\xd9")
                os.replace(tmp,p)
                assert not os.path.samefile(p,src) and hashlib.sha256(src.read_bytes()).digest()==before
                repaired.append(p.name)
            size = p.stat().st_size
            total += size
            if not os.path.samefile(p,src):
                private += size
            label = base/"labels"/(p.stem+".txt")
            lines=label.read_text().splitlines()
            total += label.stat().st_size
            private += label.stat().st_size
            empty += not lines
            for line in lines:
                c,x,y,w,h=line.split()
                x,y,w,h=map(float,(x,y,w,h))
                assert c in "0123" and len(c)==1 and w>0 and h>0 and min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)>=-1e-5,(p,line)
                counts[["D00","D10","D20","D40"][int(c)]]+=1
        assert counts==report["classes"][split] and dict(images=len(files),empty=empty)==report["after"][split]
        print(split,len(files),empty,flush=True)
    assert not manifest
    Path("reports/phase2b_verification.json").write_text(json.dumps(dict(images=len(seen),repairs=repaired,logical_bytes=total,private_payload_bytes=private),indent=2))


if __name__=="__main__":
    main()
