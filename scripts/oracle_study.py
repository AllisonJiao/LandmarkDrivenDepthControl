"""Day 7: oracle study for one shape -- error vs k for each method and each
placement (FPS, manual if present, greedy oracle-optimal = upper bound).

For every handle set it makes sure the probed basis exists (probe_basis.py),
then runs sds/evaluate.py's evaluate_rows: FPS / manual sets under every
method, opt_<method> sets only under their own method.

Outputs: results/<shape>_placement.csv and results/<shape>_placement.png
(depth error, Chamfer, volume ratio, side IoU vs k).

Usage: python scripts/oracle_study.py --shape killer_whale [--k 4 8 16]
"""
import argparse
import json
import os
import sys

import numpy as np

from common import ROOT, load_base
from handles import load_handles
from probe_basis import probe
from results import METHODS

sys.path.insert(0, str(ROOT / "sds"))
import evaluate as E  # noqa: E402

TARGETS = ROOT / "targets"


def ensure_basis(shape, hsname, methods, R=4.0):
    scene_path = str(TARGETS / shape / "scene.json")
    bdir = TARGETS / shape / "basis" / hsname
    missing = [m for m in methods if not (bdir / f"basis_{m}.json").exists()]
    if not missing:
        return
    hs = load_handles(TARGETS / shape / "handles" / f"{hsname}.json")
    base, v, u0, D = probe(scene_path, hs, missing, R)
    bdir.mkdir(parents=True, exist_ok=True)
    for m in missing:
        rec = dict(version=1, method=m, radius_edges=R, n=int(base.n), k=int(len(v)),
                   handles=[int(i) for i in v], source="probe",
                   handle_file=str(TARGETS / shape / "handles" / f"{hsname}.json"), scene=scene_path,
                   D=[[float(x) for x in col] for col in D[m].T])
        json.dump(rec, open(bdir / f"basis_{m}.json", "w"))
    print(f"  probed {hsname} for {', '.join(missing)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--gn", type=int, default=5)
    args = ap.parse_args()
    shape = args.shape
    hdir = TARGETS / shape / "handles"

    jobs = []  # (placement, k, handle set, methods)
    for k in args.k:
        if (hdir / f"fps_k{k}.json").exists():
            jobs.append(("fps", k, f"fps_k{k}", list(METHODS)))
        for m in METHODS:
            if (hdir / f"opt_{m}_k{k}.json").exists():
                jobs.append(("greedy", k, f"opt_{m}_k{k}", [m]))
    if (hdir / "manual.json").exists():
        n = len(load_handles(hdir / "manual.json").handles)
        jobs.append(("manual", n // 2, "manual", list(METHODS)))

    rows = []
    for placement, k, hsname, methods in jobs:
        ensure_basis(shape, hsname, methods)
        for r in E.evaluate_rows(shape, [hsname], methods, gn=args.gn, log=lambda *a: None):
            r["placement"], r["k_per_sheet"] = placement, k
            rows.append(r)
        o = [r for r in rows if r["handles"] == hsname and r["condition"] == "oracle"]
        print(f"{placement:7s} k={k:2d}  " + "  ".join(f"{r['method']} {r['depth_px']:.2f}" for r in o))

    out = ROOT / "results" / f"{shape}_placement.csv"
    E.CSV_FIELDS[:0] = [f for f in ("placement", "k_per_sheet") if f not in E.CSV_FIELDS]
    E.write_csv(rows, str(out))
    print(f"-> {out}")
    plot(rows, shape, ROOT / "results" / f"{shape}_placement.png")


def plot(rows, shape, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [("depth_px", "depth error (px)"), ("chamfer_px", "Chamfer (px)"),
               ("volume_ratio", "volume ratio"), ("side_iou", "side IoU (x-z)")]
    colors = dict(zip(METHODS, plt.get_cmap("tab10").colors))
    style = {"fps": ("-", "o"), "greedy": ("--", "s"), "manual": ("", "*")}
    default = next(r for r in rows if r["condition"] == "default")
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for ax, (key, label) in zip(axes, metrics):
        ax.axhline(default[key], color="k", lw=1, ls=":", label="default")
        if key == "volume_ratio":
            ax.axhline(1.0, color="0.6", lw=0.8)
        for m in METHODS:
            for pl, (ls, mk) in style.items():
                pts = sorted((r["k_per_sheet"], r[key]) for r in rows
                             if r["method"] == m and r["condition"] == "oracle" and r["placement"] == pl)
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, y, ls=ls or "none", marker=mk, color=colors[m], ms=6 if mk != "*" else 12,
                            label=f"{m} {pl}" if key == "depth_px" else None)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({r["k_per_sheet"] for r in rows}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("handles per sheet")
        ax.set_title(label)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"{shape}: oracle (best possible factors) per method; solid = FPS placement, "
                 "dashed = greedy oracle-optimal placement (upper bound, uses the GT); P3 = pre-fix")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
