"""Compare cross-split frames and render seeded class-ID inspection sheets."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path.home() / "Downloads/RDD_SPLIT"
OUT = Path("reports")
SHEETS = OUT / "figures/class_check"


def read_boxes(path):
    labels = path.parent.parent / "labels" / path.with_suffix(".txt").name
    for line in labels.read_text().splitlines():
        if line.strip():
            cls, x, y, w, h = line.split()
            x, y, w, h = map(float, (x, y, w, h))
            if w > 0 and h > 0:
                yield int(cls), x, y, w, h


def image_hash(path):
    with Image.open(path) as im:
        im.draft("L", (32, 32))
        grid = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(grid[:, 1:] > grid[:, :-1]).tobytes(), "big")


def main():
    SHEETS.mkdir(parents=True, exist_ok=True)
    frames = defaultdict(list)
    groups = defaultdict(list)
    fingerprints = {}
    hist = defaultdict(Counter)
    examples = defaultdict(list)
    for split in ("train", "val", "test"):
        for path in sorted((ROOT / split / "images").glob("*.jpg")):
            source, number = path.stem.rsplit("_", 1)
            frames[source].append((int(number), split, path))
            groups[source, split].append((int(number), path))
            fingerprints[path] = image_hash(path)
            ids = [box[0] for box in read_boxes(path)]
            hist[source].update(ids)
            for cls in sorted(set(ids)):
                examples[cls].append(path)
        print("Fingerprinted and counted", split, flush=True)

    rng = random.Random(42)
    distances = defaultdict(lambda: [[], []])
    for source, rows in sorted(frames.items()):
        ordered = sorted(rows)
        for (i, a, left), (j, b, right) in zip(ordered, ordered[1:]):
            if j-i > 1 or a == b:
                continue
            while True:
                k, control = rng.choice(groups[source, b])
                if abs(k-i) > 1:
                    break
            for key in (source, "All"):
                for bucket, other in zip(distances[key], (right, control)):
                    bucket.append((fingerprints[left] ^ fingerprints[other]).bit_count())

    with (OUT / "frame_similarity.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source","pair_type","pairs","mean_bits","p10","median","p90","fraction_le_8"])
        for key, comparison in sorted(distances.items()):
            for kind, values in zip(("neighbor","control"), comparison):
                writer.writerow([key,kind,len(values),round(np.mean(values),3),
                                 *np.percentile(values,[10,50,90]),round(np.mean(np.array(values)<=8),4)])

    countries = defaultdict(Counter)
    for source, counts in hist.items():
        countries["China" if source.startswith("China_") else source].update(counts)
    with (OUT / "class_by_country.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["country", *sorted(examples)])
        for country, counts in sorted(countries.items()):
            writer.writerow([country, *(counts[c] for c in sorted(examples))])

    rng = random.Random(42)
    manifest = {}
    for cls, pool in sorted(examples.items()):
        picks = rng.sample(pool, 12)
        manifest[cls] = [p.relative_to(ROOT).as_posix() for p in picks]
        sheet = Image.new("RGB", (1200, 4*300), "#202020")
        draw = ImageDraw.Draw(sheet)
        for idx, path in enumerate(picks):
            with Image.open(path) as im:
                im.thumbnail((392, 265))
                w, h = im.size
                left, top = idx%3*400+(400-w)//2, idx//3*300+3
                sheet.paste(im, (left,top))
            for c,x,y,bw,bh in sorted(read_boxes(path), key=lambda box: box[0]==cls):
                coords = (left+w*(x-bw/2),top+h*(y-bh/2),left+w*(x+bw/2),top+h*(y+bh/2))
                draw.rectangle(coords, outline="#ffdf00" if c==cls else "#47bcea",width=3 if c==cls else 1)
            draw.text((idx%3*400+5,idx//3*300+270),f"ID {cls} (yellow) | {path.stem}",fill="white")
        sheet.save(SHEETS / f"id_{cls}.jpg",quality=90)
    (SHEETS / "samples.json").write_text(json.dumps(manifest,indent=2))
    print("Complete: reports/frame_similarity.csv and class_check sheets", flush=True)


if __name__ == "__main__":
    main()
