"""Compare evaluation folders created by evaluate.py for one held-out split."""
import argparse
import json
from pathlib import Path
import pandas as pd


def main():
    p=argparse.ArgumentParser()
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    rows=[dict(model=f.name,**json.loads((f/"summary.json").read_text())) for f in args.folders]
    frame=pd.DataFrame(rows).sort_values("AP50_95",ascending=False)
    args.out.mkdir(exist_ok=True,parents=True)
    frame.to_csv(args.out/"comparison.csv",index=False)
    headings=list(frame.columns)
    lines=["| "+" | ".join(headings)+" |","| "+" | ".join(["---"]*len(headings))+" |"]
    for row in frame.itertuples(index=False,name=None):
        lines.append("| "+" | ".join(f"{v:.4f}" if isinstance(v,float) else str(v) for v in row)+" |")
    (args.out/"comparison.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
