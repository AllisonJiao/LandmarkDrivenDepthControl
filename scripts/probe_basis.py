"""Response matrix D of every method by probing the C++ solver
(part_b_final_plan.md §3.5), until Part A's `landmark_cli --basis` exists.

Every method is linear in the handle targets r_k = (f_k^2 - 1) u0(h_k):
    u = u0 + D r          (D: n x k, unit-free: u per u)
Column j: solve with f_j = sqrt(2) (so r_j = u0(h_j)) and every other handle
at f = 1 (r = 0, held), then D[:, j] = du / u0(h_j). One CLI call per handle
solves all methods at once.

--check also solves random factors directly and compares with u0 + D r
(should agree to ~1e-10 relative; this is A1's acceptance test, too).

Output: <out-dir>/basis_<method>.json in the final_task_division.md §6 format
  {"version": 1, "method", "radius_edges", "n", "k", "handles": [...],
   "D": [[n values] x k columns], "source": "probe", "handle_file", "scene"}
D is stored in COLUMNS (D[j] = column j). Default out-dir:
<scene dir>/basis/<handle file stem>/.

Usage:
  python scripts/probe_basis.py --scene targets/killer_whale/scene.json \
      --handles targets/killer_whale/handles/fps_k4.json --check
"""
import argparse
import json
import os
import time

import numpy as np

from cpp_bridge import run
from common import load_base
from handles import HandleSet, Handle, load_handles, resolve_vertices
from results import METHODS


def with_factors(hs, factors):
    return HandleSet(handles=[Handle(vertex=h.vertex, at=h.at, side=h.side, depth=float(f))
                              for h, f in zip(hs.handles, factors)],
                     depth_unit="factor", mesh=hs.mesh)


def probe(scene_path, hs, methods, R_edges):
    base = load_base(scene_path)
    v = resolve_vertices(base, hs)
    k = len(v)
    D = {m: np.zeros((base.n, k)) for m in methods}
    u0 = None
    for j in range(k):
        f = np.ones(k)
        f[j] = np.sqrt(2.0)
        out, runs = run(scene_path, with_factors(hs, f), methods, R_edges)
        u0 = out.u0
        for m, res, fields, err in runs:
            if err:
                raise RuntimeError(f"{m}, handle {j}: {err}")
            D[m][:, j] = fields.du / u0[v[j]]
    return base, v, u0, D


def check(scene_path, hs, methods, R_edges, v, u0, D, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.6, 1.6, len(v))
    out, runs = run(scene_path, with_factors(hs, f), methods, R_edges)
    r = (f ** 2 - 1) * u0[v]
    errs = {}
    for m, res, fields, err in runs:
        if err:
            errs[m] = float("nan")
            continue
        pred = u0 + D[m] @ r
        errs[m] = float(np.abs(pred - fields.u).max() / np.abs(fields.u - u0).max())
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--handles", required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--R", type=float, default=4.0, help="radius in edge lengths (G2, P2)")
    ap.add_argument("--out-dir")
    ap.add_argument("--check", action="store_true", help="verify on random factors")
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    hs = load_handles(args.handles)
    t = time.time()
    base, v, u0, D = probe(args.scene, hs, methods, args.R)
    stem = os.path.splitext(os.path.basename(args.handles))[0]
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.scene)), "basis", stem)
    os.makedirs(out_dir, exist_ok=True)
    for m in methods:
        rec = dict(version=1, method=m, radius_edges=args.R, n=int(base.n), k=int(len(v)),
                   handles=[int(i) for i in v], source="probe",
                   handle_file=os.path.abspath(args.handles), scene=os.path.abspath(args.scene),
                   D=[[float(x) for x in col] for col in D[m].T])
        with open(os.path.join(out_dir, f"basis_{m}.json"), "w") as fh:
            json.dump(rec, fh)
    print(f"{stem}: k={len(v)}, {len(methods)} methods, {time.time() - t:.1f} s -> {out_dir}")
    if args.check:
        errs = check(args.scene, hs, methods, args.R, v, u0, D)
        print("  check, max |u0 + D r - u_cli| / max |du|: "
              + ", ".join(f"{m} {e:.1e}" for m, e in errs.items()))


if __name__ == "__main__":
    main()
