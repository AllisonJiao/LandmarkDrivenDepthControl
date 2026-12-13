"""A1 acceptance test (final_task_division.md): the response matrix D of
landmark_cli --basis reproduces the C++ solver's own solve.

D is computed once per method; then for several sets of random factors,
u0 + D r must equal u = sgn(h) h^2 of the CLI's normal solve, for every
method, to --tol of max|u| (default 1e-10). Also checks that D hits its own
targets (D[handles] = I under hard constraints) and, with --R-px, that the
solver used that radius in pixels.

  python verify_basis.py --scene data/ellipse_nb120.json
  python verify_basis.py --scene base.json --handles handles.json --R-px 27

Without --handles, --k handles per sheet are placed by farthest-point
sampling; the first is an anchor. A handle file's depths are replaced by the
random factors (its anchors stay anchors).
"""

import argparse
import sys

import numpy as np

from common import load_base
from cpp_bridge import basis, run
from handles import Handle, HandleSet, load_handles, mesh_fingerprint, resolve_vertices
from results import METHODS


def farthest_point_handles(scene, k_per_sheet):
    """k interior vertices per sheet (component, else the sign of h0), spread
    out in x, y from the sheet's thickest vertex, so no two handles sit close
    enough to make G2/P2 ill-conditioned."""
    sheets = scene.component if scene.component is not None else np.sign(scene.h0)
    interior = np.nonzero(~scene.is_fixed & (scene.h0 != 0))[0]
    xy = scene.V[:, :2]
    chosen = []
    for sheet in np.unique(sheets[interior]):
        idx = interior[sheets[interior] == sheet]
        picked = [idx[np.argmax(np.abs(scene.h0[idx]))]]
        d = np.linalg.norm(xy[idx] - xy[picked[0]], axis=1)
        for _ in range(min(k_per_sheet, len(idx)) - 1):
            picked.append(idx[np.argmax(d)])
            d = np.minimum(d, np.linalg.norm(xy[idx] - xy[picked[-1]], axis=1))
        chosen += picked
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--handles", default=None, help="handle file (default: --k per sheet)")
    ap.add_argument("--k", type=int, default=4, help="handles per sheet without --handles")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--R", type=float, default=4.0, help="G2/P2 radius in mean edge lengths")
    ap.add_argument("--R-px", type=float, default=None, help="G2/P2 radius in canvas pixels")
    ap.add_argument("--trials", type=int, default=3, help="random factor sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-10)
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    scene = load_base(args.scene)
    if args.handles:
        given = load_handles(args.handles)
        vertices = resolve_vertices(scene, given)
        anchors = [h.anchor for h in given.handles]
    else:
        vertices = farthest_point_handles(scene, args.k)
        anchors = [i == 0 for i in range(len(vertices))]
    rng = np.random.default_rng(args.seed)

    def handle_set(factors):
        return HandleSet(handles=[Handle(vertex=int(v), depth=float(f), anchor=a)
                                  for v, f, a in zip(vertices, factors, anchors)],
                         depth_unit="factor", mesh=mesh_fingerprint(scene))

    # D depends on the handles, not on their factors
    bases = basis(args.scene, handle_set(np.ones(len(vertices))), methods, args.R, args.R_px)
    print(f"{args.scene}: {scene.n} vertices, {len(vertices)} handles "
          f"({sum(anchors)} anchors), radius "
          + (f"{args.R_px} px" if args.R_px is not None else f"{args.R} edges"))

    worst = {m: 0.0 for m in methods}
    for method in methods:
        D, ids = bases[method]
        at_handles = np.abs(D[ids] - np.eye(len(ids))).max()
        worst[method] = max(worst[method], at_handles)
        print(f"{method}: D {D.shape[0]} x {D.shape[1]}, |D[handles] - I| = {at_handles:.1e}")

    for trial in range(args.trials):
        factors = rng.uniform(0.6, 1.6, len(vertices))
        out, runs = run(args.scene, handle_set(factors), methods, args.R, R_px=args.R_px)
        if args.R_px is not None and abs(out.radius_px - args.R_px) > 1e-9 * args.R_px:
            sys.exit(f"the solver used R = {out.radius_px} px, not {args.R_px}")
        errs = []
        for method, res, f, err in runs:
            if f is None:
                sys.exit(f"{method}: {err}")
            D, _ = bases[method]
            u_cli = np.sign(f.h) * f.h**2  # normalized; D is unit-free
            u_D = out.u0 + D @ res.r
            e = np.abs(u_D - u_cli).max() / np.abs(u_cli).max()
            worst[method] = max(worst[method], e)
            errs.append(f"{method} {e:.1e}")
        print(f"trial {trial}: f in [{factors.min():.2f}, {factors.max():.2f}]  "
              f"|u0 + D r - u_cli| / max|u|: " + "  ".join(errs))

    bad = [m for m in methods if not worst[m] < args.tol]
    print("OK" if not bad else f"FAILED: {', '.join(bad)} above {args.tol:g}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
