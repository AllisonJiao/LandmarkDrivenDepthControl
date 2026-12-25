"""Independent cross-check of the response matrices D (part_b_final_plan.md
§3.5): measure D by probing the C++ solver and compare it with Part A's
landmark_cli --basis (via sds/evaluate.py get_basis, which the evaluation uses).

Every method is linear in the handle targets r_k = (f_k^2 - 1) u0(h_k):
    u = u0 + D r          (D: n x k, unit-free: u per u)
Column j: solve with f_j = sqrt(2) (so r_j = u0(h_j)) and every other handle
at f = 1 (r = 0, held), then D[:, j] = du / u0(h_j). One CLI call per handle
solves all methods at once. Solver settings (G2/P2 radius, weight) are Part
A's run config (common.solver_settings()).

--check also solves random factors directly and compares with u0 + D r.

Usage:
  python scripts/probe_basis.py --shape killer_whale --handles handles/fps_k4 --check
"""
import argparse
import sys
import time

import numpy as np

from common import ROOT, TARGETS, bridge_kwargs, load_base, solver_settings
from cpp_bridge import run
from handles import Handle, HandleSet, load_handles, resolve_vertices
from results import METHODS

sys.path.insert(0, str(ROOT / "sds"))
import evaluate as E  # noqa: E402


def with_factors(hs, factors):
    return HandleSet(handles=[Handle(vertex=h.vertex, at=h.at, side=h.side, depth=float(f))
                              for h, f in zip(hs.handles, factors)],
                     depth_unit="factor", mesh=hs.mesh)


def probe(scene_path, hs, methods, settings):
    base = load_base(scene_path)
    v = resolve_vertices(base, hs)
    D = {m: np.zeros((base.n, len(v))) for m in methods}
    u0 = None
    for j in range(len(v)):
        f = np.ones(len(v))
        f[j] = np.sqrt(2.0)
        out, runs = run(scene_path, with_factors(hs, f), methods, **bridge_kwargs(settings))
        u0 = out.u0
        for m, res, fields, err in runs:
            if err:
                raise RuntimeError(f"{m}, handle {j}: {err}")
            D[m][:, j] = fields.du / u0[v[j]]
    return v, u0, D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--handles", required=True, help="handle set name, e.g. handles/fps_k4")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--check", action="store_true", help="also verify on random factors")
    args = ap.parse_args()

    settings = solver_settings()
    scene_path = str(TARGETS / args.shape / "scene.json")
    hs = load_handles(TARGETS / args.shape / f"{args.handles}.json")
    t = time.time()
    v, u0, D = probe(scene_path, hs, args.methods, settings)
    A = E.get_basis(args.shape, args.handles, args.methods, settings)
    print(f"{args.handles}: k={len(v)}, settings {settings}, probing {time.time() - t:.1f} s")
    print("  max |D_probe - D_basis| / max |D|: "
          + ", ".join(f"{m} {np.abs(D[m] - A[m][0]).max() / np.abs(D[m]).max():.1e}" for m in args.methods))
    if args.check:
        f = np.random.default_rng(0).uniform(0.6, 1.6, len(v))
        out, runs = run(scene_path, with_factors(hs, f), args.methods, **bridge_kwargs(settings))
        r = (f ** 2 - 1) * u0[v]
        print("  random factors, max |u0 + D r - u_cli| / max |du|: " + ", ".join(
            f"{m} {np.abs(u0 + A[m][0] @ r - fields.u).max() / np.abs(fields.u - u0).max():.1e}"
            for m, res, fields, err in runs if not err))


if __name__ == "__main__":
    main()
