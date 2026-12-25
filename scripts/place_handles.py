"""B4: automatic handle sets by farthest-point sampling (FPS), per sheet.

For each sheet (front h0 > 0, back h0 < 0) pick k interior vertices:
start at the sheet's vertex with the largest |h0|, then repeatedly add the
candidate farthest in (x, y) from those already chosen. Both sheets get
handles: after Part A's P3 fix every method is one-sided, so a sheet without
handles would keep its default shape.

  --mirror (default): pick on the front sheet, then put each back handle on
      the back vertex nearest the same (x, y). Front/back pairs then share a
      position, which lets the optimizer tie their factors for front/back
      symmetric targets.
  --margin-px: candidates must be at least this far (canvas px) from the
      outline. Right at the outline u0 -> 0 and the factor f = sqrt(1 + r/u0)
      of a fitted target blows up; default 2 mean edge lengths.

Writes vertex handles (factor 1, with the mesh fingerprint) to
targets/<shape>/handles/fps_k<k>.json, k = handles PER SHEET: the files Part A's
experiment runner reads (sds/configs/experiments.json, handle_sets fps_k*).
(A's run_sds.py --handles-per-sheet has its own FPS without the outline
margin and the mirroring; the experiments use these files.)

Usage: python scripts/place_handles.py --scene targets/killer_whale/scene.json --k 4 8 16
"""
import argparse
import os

import numpy as np
from scipy.spatial import cKDTree

from common import load_base, read_json
from handles import Handle, HandleSet, mesh_fingerprint, save_handles


def fps(xy, k, seed):
    chosen = [seed]
    d = np.linalg.norm(xy - xy[seed], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(xy - xy[i], axis=1))
    return chosen


def place(scene, k, margin_px, mirror=True):
    """Vertex ids, front handles first then back, each in FPS order."""
    P = scene.V_input[:, :2]  # canvas px
    out_d = cKDTree(P[scene.is_fixed]).query(P)[0]
    ok = ~scene.is_fixed & (out_d >= margin_px)
    sheets = {+1: np.nonzero(ok & (scene.h0 > 0))[0], -1: np.nonzero(ok & (scene.h0 < 0))[0]}
    for s, c in sheets.items():
        if len(c) < k:
            raise ValueError(f"sheet {s:+d}: only {len(c)} candidates for k={k} (lower --margin-px)")

    def pick(c):
        seed = int(np.argmax(np.abs(scene.h0[c])))
        return c[fps(P[c], k, seed)]

    front = pick(sheets[+1])
    if mirror:
        back_c = sheets[-1]
        tree = cKDTree(P[back_c])
        dist, idx = tree.query(P[front])
        back = back_c[idx]
        if len(set(back.tolist())) < k:
            raise ValueError("two front handles map to the same back vertex")
        if dist.max() > 1.0:
            print(f"  note: mirrored back handles up to {dist.max():.2f} px from their front pair")
    else:
        back = pick(sheets[-1])
    return np.concatenate([front, back])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[4, 8, 16], help="handles per sheet")
    ap.add_argument("--margin-px", type=float, default=None,
                    help="min distance from the outline, px (default: 2 mean edges)")
    ap.add_argument("--no-mirror", action="store_true", help="independent FPS on the back sheet")
    ap.add_argument("--out-dir", help="default: <scene folder>/handles")
    args = ap.parse_args()

    scene = load_base(args.scene)
    mean_edge = float(read_json(args.scene).get("mean_edge", 0.0))
    margin = args.margin_px if args.margin_px is not None else 2.0 * mean_edge
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.scene)), "handles")
    os.makedirs(out_dir, exist_ok=True)
    fp = mesh_fingerprint(scene)
    for k in args.k:
        v = place(scene, k, margin, mirror=not args.no_mirror)
        hs = HandleSet(handles=[Handle(vertex=int(i), depth=1.0) for i in v],
                       depth_unit="factor", mesh=fp)
        path = os.path.join(out_dir, f"fps_k{k}.json")
        save_handles(hs, path)
        P = scene.V_input[v, :2]
        print(f"k={k:2d}/sheet -> {path}  (margin {margin:.1f} px; "
              f"min |h0| at handles {np.abs(scene.V_input[v, 2]).min():.1f} px; "
              f"min spacing {min(np.linalg.norm(P[i] - P[j]) for i in range(k) for j in range(i + 1, k)):.1f} px)")


if __name__ == "__main__":
    main()
