"""Read-only Phase 0 inventory. Run from the project root."""
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(r"C:\Users\Mercilezzz\Downloads\RDD_SPLIT")


def main():
    report = {}
    hashes = defaultdict(list)
    frames = defaultdict(list)
    anomalies = []
    for split in ("train", "val", "test"):
        folder = ROOT / split
        labels = {p.stem: p for p in (folder / "labels").glob("*.txt")}
        sizes, classes, counts, sources = (Counter() for _ in range(4))
        images = sorted((folder / "images").glob("*.jpg"))
        for index, path in enumerate(images, 1):
            key = f"{split}/{path.name}"
            match = re.fullmatch(r"(.+)_(\d+)", path.stem)
            source = match[1] if match else "unknown"
            sources[source] += 1
            if match:
                frames[source].append((int(match[2]), split))
            raw = path.read_bytes()
            hashes[hashlib.sha256(raw).hexdigest()].append(key)
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    sizes[f"{im.width}x{im.height}"] += 1
            except Exception as exc:
                anomalies.append([key, "decode", str(exc)])
            label = labels.pop(path.stem, None)
            if label is None:
                anomalies.append([key, "missing label"])
                continue
            rows = [s.split() for s in label.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
            counts[len(rows)] += 1
            for line, row in enumerate(rows, 1):
                try:
                    c, *coords = row
                    x, y, w, h = map(float, coords)
                    if not c.isdecimal() or not all(math.isfinite(v) and 0 <= v <= 1 for v in (x,y,w,h)) or min(w,h) <= 0:
                        raise ValueError("invalid YOLO row")
                    classes[c] += 1
                    if min(x-w/2,y-h/2,1-x-w/2,1-y-h/2) < -0.00001:
                        anomalies.append([key, "box extends beyond image", line])
                except ValueError:
                    anomalies.append([key, "invalid row", line])
            if index % 2000 == 0:
                print(split, index, "/", len(images), flush=True)
        anomalies.extend([str(p), "orphan label"] for p in labels.values())
        report[split] = dict(images=len(images), sizes=sizes, classes=classes,
                             boxes_per_label=counts, sources=sources)
    report["duplicate_groups"] = [v for v in hashes.values() if len(v)>1]
    near = Counter()
    for source, records in frames.items():
        records.sort()
        for (a, left), (b, right) in zip(records, records[1:]):
            if b-a <= 1 and left != right:
                near[f"{source} {'/'.join(sorted([left,right]))}"] += 1
    report["adjacent_cross_split_pairs_gap_at_most_one"] = near
    report["anomalies"] = anomalies
    dest = Path("reports/audit.json")
    dest.parent.mkdir(exist_ok=True)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temp.replace(dest)
    print("Complete:", dest, flush=True)


if __name__ == "__main__":
    main()
