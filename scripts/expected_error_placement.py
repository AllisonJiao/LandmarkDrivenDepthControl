"""Expected-error handle placement: greedy selection plus swaps, no GT.

Question: over all plausible shape changes, which handles leave the smallest
error on average, once each handle sits at its correct height?

Plausible changes.  A random pressure change dp with energy dp' M dp (the one
P3 minimizes) gives du = L^-1 M dp with covariance
    K = L^-1 M L^-T                       (interior vertices of one sheet).
P3's response to handles S is D = K[:,S] K[S,S]^-1, so P3 is also the best
linear prediction of the whole change from the handles.  What it misses is
    R(S) = K - K[:,S] K[S,S]^-1 K[S,:]    (the remaining covariance).

Score.  The height changes by dh = du / (2 |h0|) to first order, so
    e(S) = sum_i w_i R(S)_ii,   w_i = M_i / (4 max(|h0_i|, floor)^2).
The floor (--floor, a fraction of max |h0|) caps the weight near the outline,
where h0 -> 0 and the linearization fails.

Search.
  greedy  add the vertex that lowers e(S) most, k times (nested sets)
  swaps   move one handle at a time to its best vertex given the others, until
          no single move lowers e(S): a local optimum, not the global one

Front and back sheets only meet at the fixed outline and are mirror copies, so
the front sheet is solved and every handle gets its mirrored back partner, as
FPS does. Candidates are FPS's too: interior, >= margin from the outline.

The prior comes from P3. The sets can be used with every method, but the
"smallest expected error" argument holds for P3 only.

Commands:
  place    targets/<shape>/handles/ee_k<k>.json (greedy + swaps) and
           ee_greedy_k<k>.json (greedy only), k = handles per sheet
  test     known-answer checks (see cmd_test)
  compare  FPS (results/<shape>.csv) against results/<shape>_ee.csv
           -> results/expected_error_vs_fps.{csv,png}

Usage:
  python scripts/expected_error_placement.py place --shape lime
  python scripts/expected_error_placement.py test  --shape lime
  python sds/evaluate.py evaluate --shape lime --out results/lime_ee.csv \\
      --handles handles/ee_k4 handles/ee_k8 handles/ee_k16 \\
                handles/ee_greedy_k4 handles/ee_greedy_k8 handles/ee_greedy_k16
  python scripts/expected_error_placement.py compare
"""
import argparse
import csv

import numpy as np
from scipy.spatial import cKDTree

from common import ROOT, TARGETS, load_base, read_json, solver_settings
from handles import Handle, HandleSet, mesh_fingerprint, save_handles

FLOOR = 0.1  # fraction of max |h0|


# --- the score and the search (any covariance K, weights w) -----------------------

def expected_error(K, w, S):
    """e(S), directly from the definition."""
    S = list(S)
    if not S:
        return float(w @ np.diag(K))
    KS = K[:, S]
    return float(w @ (np.diag(K) - np.einsum("ij,ji->i", KS, np.linalg.solve(K[np.ix_(S, S)], KS.T))))


def gains(K, w, S, cand):
    """How much adding each candidate to S lowers e: with R = R(S),
    gain(v) = sum_i w_i R_iv^2 / R_vv."""
    S = list(S)
    R = K[:, cand]
    if S:
        R = R - K[:, S] @ np.linalg.solve(K[np.ix_(S, S)], K[np.ix_(S, cand)])
    var, var0 = R[cand, np.arange(len(cand))], K[cand, cand]
    ok = var > 1e-9 * var0  # else S already determines the vertex
    return np.where(ok, (w @ (R * R)) / np.where(ok, var, 1.0), 0.0)


def greedy(K, w, cand, k):
    S = []
    for _ in range(k):
        S.append(int(cand[np.argmax(gains(K, w, S, cand))]))
    return S


def swap(K, w, cand, S, max_sweeps=50, tol=1e-9):
    """Best single moves, handle by handle, until none helps. Returns
    (S, number of moves)."""
    S, total, moves = list(S), float(w @ np.diag(K)), 0
    for _ in range(max_sweeps):
        moved = False
        for i in range(len(S)):
            rest = S[:i] + S[i + 1:]
            g = gains(K, w, rest, cand)
            j = int(np.argmax(g))
            if g[j] > g[np.nonzero(cand == S[i])[0][0]] + tol * total:
                S[i], moved, moves = int(cand[j]), True, moves + 1
        if not moved:
            return S, moves
    raise RuntimeError(f"swaps still moving after {max_sweeps} sweeps")


# --- one sheet of a scene ---------------------------------------------------------

class FrontSheet:
    """K, weights and candidates on the front sheet; indices are local, F maps
    them to mesh vertices."""

    def __init__(self, shape, floor=FLOOR):
        path = TARGETS / shape / "scene.json"
        self.scene = s = load_base(path)
        P = s.V_input[:, :2]
        self.F = F = np.nonzero(~s.is_fixed & (s.h0 > 0))[0]
        Li = np.linalg.inv(s.L[F][:, F].toarray())
        K = (Li * s.M[F]) @ Li.T
        self.K = (K + K.T) / 2
        h0 = np.abs(s.h0[F])
        self.w = s.M[F] / (4 * np.maximum(h0, floor * h0.max()) ** 2)
        self.mean_edge = float(read_json(path)["mean_edge"])
        margin = 2.0 * self.mean_edge  # place_handles.py's default
        self.cand = np.nonzero(cKDTree(P[s.is_fixed]).query(P[F])[0] >= margin)[0]

    def patterns(self, method):
        """C (front x front): column v is the du of a lone handle at v, up to
        scale, so handles S reach u0 + span C[:, S], and the response is
        D = C[:, S] C[S, S]^-1. As in src/landmarksolver.cpp:
          P1  L^-1 M e_v           unit pressure at v
          P2  L^-1 M falloff(v)    a pressure bump of the configured radius
          P3  K[:, v]              the smoothest pressure (symmetric)"""
        if method == "P3":
            return self.K
        s, F = self.scene, self.F
        W = np.eye(len(F))
        if method == "P2":
            cfg, P = solver_settings(), s.V_input[F][:, :2]
            R = cfg["radius_px"] or cfg["radius"] * float(self.mean_edge)
            t2 = ((P[:, None] - P[None]) ** 2).sum(-1) / R ** 2
            W = np.where(t2 < 1, (1 - np.minimum(t2, 1)) ** 3, 0.0)
        elif method != "P1":
            raise ValueError(f"no patterns for {method}")
        return np.linalg.solve(s.L[F][:, F].toarray(), s.M[F][:, None] * W)

    def local(self, vertices):
        """Front handles of a set, as local indices."""
        pos = {int(v): i for i, v in enumerate(self.F)}
        return [pos[int(v)] for v in vertices if int(v) in pos]

    def error(self, S):
        """e(S) as a fraction of e(no handles)."""
        return expected_error(self.K, self.w, S) / expected_error(self.K, self.w, [])


def fps_front(sheet, shape, k):
    d = read_json(TARGETS / shape / "handles" / f"fps_k{k}.json")
    return sheet.local([h["vertex"] for h in d["handles"]])


def write_set(sheet, perm, S, path):
    front = [int(sheet.F[i]) for i in S]
    save_handles(HandleSet(handles=[Handle(vertex=v, depth=1.0) for v in front + [int(perm[v]) for v in front]],
                           depth_unit="factor", mesh=mesh_fingerprint(sheet.scene)), str(path))


def cmd_place(args):
    from greedy_placement import mirror_map
    sheet = FrontSheet(args.shape, args.floor)
    perm = mirror_map(sheet.scene)
    out = TARGETS / args.shape / "handles"
    order = greedy(sheet.K, sheet.w, sheet.cand, max(args.k))
    print(f"{args.shape}: {len(sheet.cand)} candidates; expected error, % of no handles")
    for k in args.k:
        S, moves = swap(sheet.K, sheet.w, sheet.cand, order[:k])
        write_set(sheet, perm, order[:k], out / f"ee_greedy_k{k}.json")
        write_set(sheet, perm, S, out / f"ee_k{k}.json")
        print(f"  k={k:2d}/sheet  FPS {100 * sheet.error(fps_front(sheet, args.shape, k)):6.2f}  "
              f"greedy {100 * sheet.error(order[:k]):6.2f}  greedy+swaps {100 * sheet.error(S):6.2f}  ({moves} moves)")


# --- checks -----------------------------------------------------------------------

def cmd_test(args):
    """1 a 4-point example worked by hand, where greedy is not the best pair
    2 this K against the C++ solver's P3 response
    3 e(S) against the average error over simulated random changes
    4 swaps end where no single move helps (scored directly); random starts
      show how far that local optimum is from others"""
    ok = True

    def check(name, good, detail):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {name}: {detail}")

    rho = np.array([[1, .8, .5, 0], [.8, 1, .8, .1], [.5, .8, 1, .3], [0, .1, .3, 1]])
    sd = np.array([2, 2, 2, 1.0])
    K, w, c = rho * np.outer(sd, sd), np.ones(4), np.arange(4)
    g = greedy(K, w, c, 2)
    s, _ = swap(K, w, c, g)
    eg, es = expected_error(K, w, g), expected_error(K, w, s)
    check("hand example", g == [1, 2] and sorted(s) == [0, 2] and abs(eg - 2.078) < 2e-3 and abs(es - 1.467) < 2e-3,
          f"greedy {g} {eg:.3f}, swaps {sorted(s)} {es:.3f}")

    from cpp_bridge import basis
    from common import bridge_kwargs
    from handles import load_handles, resolve_vertices
    sheet = FrontSheet(args.shape, args.floor)
    scene, K, w, cand = sheet.scene, sheet.K, sheet.w, sheet.cand
    k = args.k[0]
    path = TARGETS / args.shape / "handles" / f"ee_k{k}.json"
    hs = load_handles(path)
    D, _ = basis(str(TARGETS / args.shape / "scene.json"), hs, ["P3"], **bridge_kwargs(solver_settings()))["P3"]
    S = sheet.local(resolve_vertices(scene, hs))
    Dk = K[:, S] @ np.linalg.inv(K[np.ix_(S, S)])
    diff = np.abs(D[sheet.F][:, :len(S)] - Dk).max()
    check("P3 response vs C++", diff < 1e-8, f"max difference {diff:.1e}")

    rng, n = np.random.default_rng(0), 4000
    dp = rng.standard_normal((len(sheet.F), n)) / np.sqrt(scene.M[sheet.F])[:, None]
    du = np.linalg.solve(scene.L[sheet.F][:, sheet.F].toarray(), scene.M[sheet.F][:, None] * dp)
    per = w @ (du - D[sheet.F][:, :len(S)] @ du[S]) ** 2
    e, se = expected_error(K, w, S), per.std() / np.sqrt(n)
    check("simulated changes", abs(per.mean() - e) < 4 * se,
          f"formula {e:.4e}, average of {n} {per.mean():.4e} +- {se:.1e}")

    rng = np.random.default_rng(1)
    e = expected_error(K, w, S)
    trial = min(expected_error(K, w, S[:i] + [int(v)] + S[i + 1:])
                for i in range(len(S)) for v in rng.choice(cand, 60, replace=False) if v not in S)
    g_min = min(float(gains(K, w, S[:i] + S[i + 1:], cand).max()
                      - (expected_error(K, w, S[:i] + S[i + 1:]) - e)) for i in range(len(S)))
    g_max = max(float(gains(K, w, S[:i] + S[i + 1:], cand).max()
                      - (expected_error(K, w, S[:i] + S[i + 1:]) - e)) for i in range(len(S)))
    total = expected_error(K, w, [])
    check("no single move helps", trial >= e and abs(g_min) < 1e-8 * total and g_max < 1e-8 * total,
          f"best of {60 * len(S)} random moves is {trial / e:.4f} x e(S)")
    starts = [expected_error(K, w, swap(K, w, cand, [int(v) for v in rng.choice(cand, k, replace=False)])[0]) / e
              for _ in range(10)]
    print(f"  info random starts + swaps: {min(starts):.4f} to {max(starts):.4f} x e(S)")
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


# --- comparison with FPS ----------------------------------------------------------

LABEL = {"fps": "FPS", "ee_greedy": "expected error, greedy", "ee": "expected error, greedy + swaps"}


def cmd_compare(args):
    rows = []
    for shape in args.shapes:
        for name in (f"{shape}.csv", f"{shape}_ee.csv"):
            with open(ROOT / "results" / name, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    placement, k = r["handles"].split("/")[-1].rsplit("_k", 1)
                    if r["condition"] == "oracle" and placement in LABEL:
                        rows.append(dict(shape=shape, placement=placement, k_per_sheet=int(k), method=r["method"],
                                         **{q: float(r[q]) for q in ("depth_px", "chamfer_px", "volume_ratio",
                                                                     "side_iou", "f_min", "f_max")},
                                         at_bound=int(r["at_bound"])))
    err = {(r["shape"], r["placement"], r["k_per_sheet"], r["method"]): r["depth_px"] for r in rows}
    ks = sorted({r["k_per_sheet"] for r in rows})
    out = ROOT / "results" / "expected_error_vs_fps"
    with open(f"{out}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print("P3 oracle depth error, px: FPS / greedy / greedy+swaps")
    for s in args.shapes + ["mean"]:
        cells = []
        for k in ks:
            v = [np.mean([err[t, p, k, "P3"] for t in (args.shapes if s == "mean" else [s])]) for p in LABEL]
            cells.append(f"k={k:2d}: " + " / ".join(f"{x:5.2f}" for x in v))
        print(f"  {s:13s}" + "   ".join(cells))
    print("greedy+swaps against FPS, every method: shapes better, mean change (px)")
    for m in sorted({r["method"] for r in rows}):
        d = {k: np.array([err[s, "ee", k, m] - err[s, "fps", k, m] for s in args.shapes]) for k in ks}
        print(f"  {m}  " + "   ".join(f"k={k:2d}: {int((x < 0).sum())}/{len(x)} {x.mean():+6.2f}" for k, x in d.items()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"fps": ("#2a78d6", "-", "o"), "ee_greedy": ("#8a8a86", "--", "s"), "ee": ("#eb6834", "-", "D")}
    fig, axes = plt.subplots(1, len(args.shapes), figsize=(3.1 * len(args.shapes), 3.4), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), args.shapes):
        for p, (col, ls, mk) in style.items():
            ax.plot(ks, [err[s, p, k, "P3"] for k in ks], color=col, ls=ls, marker=mk, ms=5, lw=2, label=LABEL[p])
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_title(s.replace("_", " "))
        ax.set_xlabel("handles per sheet")
        ax.grid(axis="y", color="0.9")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("P3 oracle depth error (px)")
    np.atleast_1d(axes)[0].set_ylim(bottom=0)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(f"{out}.png", dpi=130)
    print(f"-> {out}.csv, {out}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("place", "test"):
        p = sub.add_parser(name)
        p.add_argument("--shape", required=True)
        p.add_argument("--k", type=int, nargs="+", default=[4, 8, 16], help="handles per sheet")
        p.add_argument("--floor", type=float, default=FLOOR, help="height floor of the weights, fraction of max |h0|")
    c = sub.add_parser("compare")
    c.add_argument("--shapes", nargs="+", default=["killer_whale", "blub", "avocado", "kiwi", "lime"])
    args = ap.parse_args()
    {"place": cmd_place, "test": cmd_test, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
