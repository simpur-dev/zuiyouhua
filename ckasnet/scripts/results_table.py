"""Aggregate results from eval.json files into a single Markdown table.

Compares CKASnet (our runs) against the paper-reported numbers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


PAPER_TABLE = {
    "acdc": {
        "mean_dice_pct": 92.43,   # CKASnet row (Table 2) – to be filled
        "per_class": {
            "RV": 90.62, "MYO": 90.91, "LV": 95.75,
        },
    },
    "synapse": {
        "mean_dice_pct": 86.15,   # CKASnet row (Table 4)
        "mean_hd95_px": 12.91,
        "per_class": {
            "Aorta": 91.62, "GB": 71.65, "KL": 84.21, "KR": 81.34,
            "Liver": 95.42, "Pancreas": 73.92, "Spleen": 91.78, "Stomach": 80.27,
        },
    },
}


def fmt(x, scale=1.0, fmtstr="{:.2f}", na="-"):
    if x is None:
        return na
    try:
        return fmtstr.format(scale * x)
    except Exception:
        return na


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evals", nargs="+", required=True,
                   help="paths to eval.json files")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rows = []
    for ev in args.evals:
        ev_path = Path(ev)
        d = json.load(open(ev_path))
        rows.append({"name": ev_path.parent.name, "file": ev_path.name, **d})

    md = ["# CKASnet reproduction — final eval table\n"]
    for r in rows:
        ds = r["dataset"]
        md.append(f"## {r['name']}  ({ds}, {r.get('variant', '?')}, inference={r.get('inference','?')})\n")
        md.append(f"- num slices: {r['num_slices']}\n")
        md.append(f"- mean Dice: **{fmt(r.get('mean_dice_pct'))}%** "
                  f"(paper CKASnet: {PAPER_TABLE[ds]['mean_dice_pct']:.2f}%)\n")
        if r.get("mean_hd95_px") is not None:
            md.append(f"- mean HD95: **{fmt(r.get('mean_hd95_px'))} px** "
                      f"(paper CKASnet: {PAPER_TABLE[ds]['mean_hd95_px']:.2f} px)\n")
        if r.get("per_class_dice_pct"):
            md.append("\n| class | ours Dice (%) | paper Dice (%) |\n|---|---|---|")
            for k, v in r["per_class_dice_pct"].items():
                paper_v = PAPER_TABLE[ds]["per_class"].get(k, "")
                md.append(f"| {k} | {fmt(v)} | {paper_v} |")
            md.append("")
        if r.get("per_class_hd95_px"):
            md.append("\n| class | ours HD95 (px) | paper HD95 (px) |\n|---|---|---|")
            paper_hd = PAPER_TABLE[ds].get("per_class_hd95", {})
            for k, v in r["per_class_hd95_px"].items():
                paper_v = paper_hd.get(k, "")
                md.append(f"| {k} | {fmt(v, fmtstr='{:.2f}')} | {paper_v} |")
            md.append("")

    out_text = "\n".join(md)
    if args.out:
        Path(args.out).write_text(out_text)
        print(f"saved {args.out}")
    print(out_text)


if __name__ == "__main__":
    main()