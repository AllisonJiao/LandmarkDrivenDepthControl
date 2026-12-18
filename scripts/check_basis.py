"""Structural checks of probed (or exported) response matrices D, independent
of how D was computed. For each method:
  |D[handles] - I|   hard constraints: handle j moves by exactly r_j and every
                     other handle is held -> D restricted to the handle rows is
                     the identity (expect ~1e-15)
  outline            outline vertices are fixed at u = 0 -> zero rows (expect 0)
  leak               max |column| on the other sheet / on the handle's sheet,
                     worst over all columns (0 for one-sided methods; P3 before
                     Part A's interior-row fix is not one-sided)
  mirror             front column j vs back column j+k at mirrored vertices,
                     relative (expect ~1e-15 when the sheets are mirror copies
                     and handles were placed with --mirror)
  reach              max |column| farther than 1.5 R_px from its handle
                     (0 = local in height; P-methods change pressure locally
                     but heights globally)

Usage: python scripts/check_basis.py --scene targets/killer_whale/scene.json \
           --basis-dir targets/killer_whale/basis/fps_k4
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from common import load_base, read_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--basis-dir", required=True)
    args = ap.parse_args()

    s = load_base(args.scene)
    radius_px = float(read_json(args.scene).get("radius_px") or 0.0)
    P = s.V_input[:, :2]
    front = ~s.is_fixed & (s.h0 > 0)
    back = ~s.is_fixed & (s.h0 < 0)
    fr, bk = np.nonzero(front)[0], np.nonzero(back)[0]
    dist, idx = cKDTree(P[bk]).query(P[fr])
    mirrored_sheets = dist.max() < 1e-6
    mir = bk[idx]

    print(f"{'method':6s} {'|D[h]-I|':>9s} {'outline':>8s} {'leak':>6s} {'mirror':>8s} {'reach':>7s}")
    for path in sorted(glob.glob(os.path.join(args.basis_dir, "basis_*.json"))):
        b = json.load(open(path))
        D = np.asarray(b["D"]).T  # stored as columns
        h = np.asarray(b["handles"])
        eye = np.abs(D[h] - np.eye(len(h))).max()
        outline = np.abs(D[s.is_fixed]).max()
        leak, reach = 0.0, 0.0
        for j, v in enumerate(h):
            own, other = (front, back) if s.h0[v] > 0 else (back, front)
            col = np.abs(D[:, j])
            leak = max(leak, col[other].max() / col[own].max())
            if radius_px:
                far = own & (np.linalg.norm(P - P[v], axis=1) > 1.5 * radius_px)
                reach = max(reach, col[far].max() if far.any() else 0.0)
        mirror = float("nan")
        hf = [j for j, v in enumerate(h) if s.h0[v] > 0]
        if mirrored_sheets and len(hf) * 2 == len(h):
            k = len(hf)
            mirror = max(np.abs(D[fr, j] - D[mir, j + k]).max() / np.abs(D[fr, j]).max() for j in range(k))
        print(f"{b['method']:6s} {eye:9.1e} {outline:8.1e} {leak:6.3f} {mirror:8.1e} {reach:7.3f}")


if __name__ == "__main__":
    main()
