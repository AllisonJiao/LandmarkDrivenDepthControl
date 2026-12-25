"""Structural checks of the response matrices D of a handle set (the ones the
evaluation uses: sds/evaluate.py get_basis, from landmark_cli --basis under
Part A's solver settings), independent of how D was computed. Part A's
sds/check_basis.py checks D against the solver instead. For each method:
  |D[handles] - I|   hard constraints: handle j moves by exactly r_j and every
                     other handle is held -> identity on the handle rows (~1e-15)
  outline            outline vertices are fixed at u = 0 -> zero rows (0)
  leak               max |column| on the other sheet / on the handle's sheet,
                     worst over all columns (0 for one-sided methods; all
                     methods since Part A's interior-row P3, A2)
  mirror             front column j vs back column j+k at mirrored vertices,
                     relative (~1e-15 for mirror-copy sheets and mirrored handles)
  reach              max |column| farther than 1.5 R_px from its handle
                     (0 = local in height; P-methods change heights globally)

Usage: python scripts/check_basis_structure.py --shape killer_whale --handles handles/fps_k4
"""
import argparse
import sys

import numpy as np
from scipy.spatial import cKDTree

from common import ROOT, TARGETS, load_base, read_json, solver_settings
from results import METHODS

sys.path.insert(0, str(ROOT / "sds"))
import evaluate as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--handles", required=True, help="handle set name, e.g. handles/fps_k4")
    args = ap.parse_args()

    settings = solver_settings()
    scene_path = TARGETS / args.shape / "scene.json"
    s = load_base(scene_path)
    radius_px = settings["radius_px"] or settings["radius"] * float(read_json(scene_path)["mean_edge"])
    P = s.V_input[:, :2]
    front = ~s.is_fixed & (s.h0 > 0)
    back = ~s.is_fixed & (s.h0 < 0)
    fr, bk = np.nonzero(front)[0], np.nonzero(back)[0]
    dist, idx = cKDTree(P[bk]).query(P[fr])
    mirrored_sheets = dist.max() < 1e-6
    mir = bk[idx]

    bases = E.get_basis(args.shape, args.handles, list(METHODS), settings)
    print(f"{args.handles}: settings {settings}, falloff radius {radius_px:.1f} px")
    print(f"{'method':6s} {'|D[h]-I|':>9s} {'outline':>8s} {'leak':>6s} {'mirror':>8s} {'reach':>7s}")
    for m in METHODS:
        D, h = bases[m]
        eye = np.abs(D[h] - np.eye(len(h))).max()
        outline = np.abs(D[s.is_fixed]).max()
        leak, reach = 0.0, 0.0
        for j, v in enumerate(h):
            own, other = (front, back) if s.h0[v] > 0 else (back, front)
            col = np.abs(D[:, j])
            leak = max(leak, col[other].max() / col[own].max())
            far = own & (np.linalg.norm(P - P[v], axis=1) > 1.5 * radius_px)
            reach = max(reach, col[far].max() if far.any() else 0.0)
        mirror = float("nan")
        hf = [j for j, v in enumerate(h) if s.h0[v] > 0]
        if mirrored_sheets and len(hf) * 2 == len(h):
            k = len(hf)
            mirror = max(np.abs(D[fr, j] - D[mir, j + k]).max() / np.abs(D[fr, j]).max() for j in range(k))
        print(f"{m:6s} {eye:9.1e} {outline:8.1e} {leak:6.3f} {mirror:8.1e} {reach:7.3f}")


if __name__ == "__main__":
    main()
