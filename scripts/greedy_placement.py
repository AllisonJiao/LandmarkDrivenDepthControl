"""Greedy oracle-optimal handle placement (part_b_final_plan.md §3.9).

An ORACLE-ONLY upper bound: it uses the GT, is computed per method, and is
never used for SDS runs.

Why it is cheap.  Every method's response matrix is D = C (BC)^-1 (G1-P2) or
Q^-1 B^T (B Q^-1 B^T)^-1 (P3): column v of C does not depend on the other
handles, so the shapes a handle set S can reach are u0 + span{g_v : v in S},
with g_v the response to a LONE handle at v. Placement = subset selection.

  probe   lone-handle patterns g_v for candidate front vertices (interior,
          >= margin from the outline, ~grid px apart, plus the FPS handles);
          back-sheet patterns follow by the front/back mirror map (the
          sheets are mirror copies; check_basis.py verifies D's symmetry).
          -> targets/<shape>/basis/_candidates.npz (stamped with the
          solver settings; select/test refuse a stale file)
  test    (1) span check: each FPS set's probed D lies in span{g_v} of its
          handles; (2) synthetic GT from an FPS set with random factors:
          greedy must drive the u-residual to ~0 by that k.
  select  greedy forward selection (orthogonal matching pursuit) of mirrored
          front/back PAIRS per method, minimizing the M-weighted u-residual
          over valid vertices (unbounded); writes nested sets
          targets/<shape>/handles/opt_<method>_k<k>.json (k per sheet; not named
          in sds/configs/experiments.json, so never run with SDS).
          Evaluate them with probe_basis.py + sds/evaluate.py like FPS sets.

Usage:
  python scripts/greedy_placement.py probe  --shape killer_whale [--grid-px 10]   (~5 min)
  python scripts/greedy_placement.py test   --shape killer_whale
  python scripts/greedy_placement.py select --shape killer_whale --k 4 8 16
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from common import ROOT, TARGETS, bridge_kwargs, load_base, read_json, solver_settings
from cpp_bridge import run
from handles import Handle, HandleSet, load_handles, mesh_fingerprint, resolve_vertices, save_handles
from results import METHODS

sys.path.insert(0, str(ROOT / "sds"))
import evaluate as E  # noqa: E402



def mirror_map(scene):
    """perm[i] = the vertex at the same (x, y) on the other sheet; outline
    vertices map to themselves."""
    P = scene.V_input[:, :2]
    perm = np.arange(scene.n)
    fr = np.nonzero(~scene.is_fixed & (scene.h0 > 0))[0]
    bk = np.nonzero(~scene.is_fixed & (scene.h0 < 0))[0]
    d1, i1 = cKDTree(P[bk]).query(P[fr])
    d2, i2 = cKDTree(P[fr]).query(P[bk])
    if max(d1.max(), d2.max()) > 1e-6:
        raise ValueError("front and back sheets are not mirror copies; probe both sheets instead")
    perm[fr], perm[bk] = bk[i1], fr[i2]
    return perm


def candidates(scene, grid_px, margin_px, extra=()):
    P = scene.V_input[:, :2]
    out_d = cKDTree(P[scene.is_fixed]).query(P)[0]
    ok = np.nonzero(~scene.is_fixed & (scene.h0 > 0) & (out_d >= margin_px))[0]
    # one vertex per grid cell: the one closest to the cell centre
    cell = np.floor(P[ok] / grid_px).astype(int)
    centre = (cell + 0.5) * grid_px
    dist = np.linalg.norm(P[ok] - centre, axis=1)
    order = np.lexsort((dist, cell[:, 1], cell[:, 0]))
    _, first = np.unique(cell[order], axis=0, return_index=True)
    chosen = set(ok[order[first]].tolist()) | {int(v) for v in extra}
    return np.array(sorted(chosen), dtype=np.int64)


def probe_one(scene_path, fp, v, methods, settings):
    hs = HandleSet(handles=[Handle(vertex=int(v), depth=float(np.sqrt(2.0)))], depth_unit="factor", mesh=fp)
    out, runs = run(scene_path, hs, methods, **bridge_kwargs(settings))
    cols = {}
    for m, res, fields, err in runs:
        if err:
            raise RuntimeError(f"vertex {v}, {m}: {err}")
        cols[m] = fields.du / out.u0[v]
    return cols


def fps_sets(shape):
    """FPS sets targets/<shape>/handles/fps_k<k>.json (not copies like fps_k4_mod)."""
    import re
    return sorted((p for p in (TARGETS / shape / "handles").glob("fps_k*.json")
                   if re.fullmatch(r"fps_k\d+", p.stem)), key=lambda p: int(p.stem[5:]))


def fps_front_handles(shape, scene):
    out = []
    for p in fps_sets(shape):
        v = resolve_vertices(scene, load_handles(p))
        out += [int(x) for x in v if scene.h0[x] > 0]
    return out


def cmd_probe(args):
    scene_path = str(TARGETS / args.shape / "scene.json")
    scene = load_base(scene_path)
    mean_edge = float(read_json(scene_path).get("mean_edge", 0.0))
    margin = args.margin_px if args.margin_px is not None else 2.0 * mean_edge
    cand = candidates(scene, args.grid_px, margin, extra=fps_front_handles(args.shape, scene))
    fp = mesh_fingerprint(scene)
    settings = solver_settings()
    print(f"solver settings {settings}")
    print(f"{len(cand)} front candidates (grid {args.grid_px} px, margin {margin:.1f} px), "
          f"{len(METHODS)} methods, {args.jobs} parallel CLI runs")
    G = {m: np.zeros((scene.n, len(cand))) for m in METHODS}
    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as ex:
        for j, cols in enumerate(ex.map(lambda v: probe_one(scene_path, fp, v, METHODS, settings), cand)):
            for m in METHODS:
                G[m][:, j] = cols[m]
            if (j + 1) % 50 == 0:
                print(f"  {j + 1}/{len(cand)}  {time.time() - t0:.0f} s", flush=True)
    out = TARGETS / args.shape / "basis" / "_candidates.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, vertices=cand, perm=mirror_map(scene), grid_px=args.grid_px, margin_px=margin,
                        settings=json.dumps(settings),
                        **{f"G_{m}": G[m].astype(np.float64) for m in METHODS})
    print(f"-> {out}  ({time.time() - t0:.0f} s)")


def load_candidates(shape):
    z = np.load(TARGETS / shape / "basis" / "_candidates.npz")
    have = json.loads(str(z["settings"])) if "settings" in z else None
    if have != solver_settings():
        raise SystemExit(f"_candidates.npz was probed with settings {have}, now {solver_settings()}: "
                         "run `greedy_placement.py probe` again")
    return z["vertices"], z["perm"], {m: z[f"G_{m}"] for m in METHODS}


def pair_columns(G, perm, j):
    """Front pattern j and its mirrored back pattern."""
    g = G[:, j]
    return np.c_[g, g[perm]]


def greedy(G, perm, A_w, y_w, kmax, log=None):
    """OMP over mirrored pairs in the weighted space: A_w = sqrt(w) * rows of
    valid vertices (a function applied to a full-length vector), y_w target.
    Returns the chosen candidate indices (in order) and the residual norms."""
    nc = G.shape[1]
    X = np.stack([A_w(G[:, j]) for j in range(nc)], 1)          # front
    Xb = np.stack([A_w(G[:, j][perm]) for j in range(nc)], 1)   # back
    Q = np.zeros((len(y_w), 0))
    res = y_w.copy()
    chosen, norms = [], [float(np.linalg.norm(res))]
    for _ in range(kmax):
        Fp = X - Q @ (Q.T @ X)
        Bp = Xb - Q @ (Q.T @ Xb)
        # gain of adding the pair = || projection of res onto span{Fp_j, Bp_j} ||^2
        a, b, c = (Fp * Fp).sum(0), (Fp * Bp).sum(0), (Bp * Bp).sum(0)
        p, q = Fp.T @ res, Bp.T @ res
        det = a * c - b * b
        eps = 1e-12 * max(1.0, float(a.max()))
        gain = np.where(det > eps * a.max(), (c * p * p - 2 * b * p * q + a * q * q) / np.maximum(det, eps),
                        np.where(a > eps, p * p / np.maximum(a, eps), 0.0))
        gain[chosen] = -np.inf
        j = int(np.argmax(gain))
        chosen.append(j)
        for col in (Fp[:, j], Bp[:, j]):
            col = col - Q @ (Q.T @ col)
            nrm = np.linalg.norm(col)
            if nrm > 1e-10 * max(1.0, np.linalg.norm(X[:, j])):
                Q = np.c_[Q, col / nrm]
        res = y_w - Q @ (Q.T @ y_w)
        norms.append(float(np.linalg.norm(res)))
        if log:
            log(len(chosen), j, norms[-1])
    return chosen, norms


def weighted_problem(scene, t, c):
    h_gt, valid = E.gt_heights(scene, t, c)
    u_gt = E.to_u(np.where(valid, h_gt, 0.0))
    I = np.nonzero(valid)[0]
    sw = np.sqrt(scene.M[I])
    return (lambda vec: sw * vec[I]), sw * (u_gt[I] - scene.u0[I])


def write_set(shape, scene, cand, perm, chosen, k, name):
    front = [int(cand[j]) for j in chosen[:k]]
    back = [int(perm[v]) for v in front]
    hs = HandleSet(handles=[Handle(vertex=v, depth=1.0) for v in front + back],
                   depth_unit="factor", mesh=mesh_fingerprint(scene))
    path = TARGETS / shape / "handles" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_handles(hs, str(path))
    return path


def cmd_select(args):
    scene = load_base(str(TARGETS / args.shape / "scene.json"))
    t = E.Target(args.shape)
    c = E.z_offset(t)[0]
    cand, perm, G = load_candidates(args.shape)
    A_w, y_w = weighted_problem(scene, t, c)
    for m in args.methods:
        chosen, norms = greedy(G[m], perm, A_w, y_w, max(args.k))
        rel = np.array(norms) / norms[0]
        for k in args.k:
            p = write_set(args.shape, scene, cand, perm, chosen, k, f"opt_{m}_k{k}")
            print(f"{m}: k={k:2d}/sheet  u-residual {rel[k]:.3f} of default  -> {p.name}")


def cmd_test(args):
    scene_path = str(TARGETS / args.shape / "scene.json")
    scene = load_base(scene_path)
    cand, perm, G = load_candidates(args.shape)
    col = {int(v): j for j, v in enumerate(cand)}
    print("(1) span check: --basis D of each FPS set vs span of its lone-handle patterns")
    for p in fps_sets(args.shape):
        v = resolve_vertices(scene, load_handles(p))
        bases = E.get_basis(args.shape, f"handles/{p.stem}", list(METHODS))
        k = len(v) // 2
        worst = {}
        for m in METHODS:
            D, _ = bases[m]
            B = np.concatenate([np.c_[G[m][:, col[int(x)]]] for x in v[:k]] +
                               [np.c_[G[m][:, col[int(x)]][perm]] for x in v[:k]], 1)
            coef, *_ = np.linalg.lstsq(B, D, rcond=None)
            worst[m] = float(np.abs(B @ coef - D).max() / np.abs(D).max())
        print(f"  {p.stem}: max relative residual " + ", ".join(f"{m} {e:.1e}" for m, e in worst.items()))

    print("(2) synthetic GT: FPS k=4 handles, random factors in [0.7, 1.4], exact u (no raster)")
    hs = load_handles(TARGETS / args.shape / "handles" / "fps_k4.json")
    v = resolve_vertices(scene, hs)
    f = np.random.default_rng(1).uniform(0.7, 1.4, len(v))
    h_true = E.solve_heights(scene_path, hs, f, list(METHODS), solver_settings())
    I = np.nonzero(~scene.is_fixed)[0]
    sw = np.sqrt(scene.M[I])
    A_w = lambda vec: sw * vec[I]  # noqa: E731
    for m in METHODS:
        y_w = sw * (E.to_u(h_true[m])[I] - scene.u0[I])
        chosen, norms = greedy(G[m], perm, A_w, y_w, 6)
        rel = np.array(norms) / norms[0]
        hit = sorted(int(cand[j]) for j in chosen[:4]) == sorted(int(x) for x in v[:4])
        print(f"  {m}: u-residual after 4 pairs {rel[4]:.1e} (6 pairs {rel[6]:.1e}); "
              f"picked the true handles: {hit}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--shape", required=True)
    p.add_argument("--grid-px", type=float, default=10.0)
    p.add_argument("--margin-px", type=float, default=None, help="default: 2 mean edges (as FPS)")
    p.add_argument("--jobs", type=int, default=4)
    s = sub.add_parser("select")
    s.add_argument("--shape", required=True)
    s.add_argument("--k", type=int, nargs="+", default=[4, 8, 16], help="handles per sheet")
    s.add_argument("--methods", nargs="+", default=list(METHODS))
    t = sub.add_parser("test")
    t.add_argument("--shape", required=True)
    args = ap.parse_args()
    {"probe": cmd_probe, "select": cmd_select, "test": cmd_test}[args.cmd](args)


if __name__ == "__main__":
    main()
