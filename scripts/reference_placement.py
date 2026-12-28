"""GT-optimized placement for P1, P2 or P3: handles chosen USING THE REAL SHAPE.

Not a method and never for SDS runs. It shows how much a better placement could
still gain over FPS and expected error at the same handle count.

A method with handles S reaches u0 + span{C[:, v] : v in S} on each sheet (C:
FrontSheet.patterns in expected_error_placement.py); the sheets share positions, not factors.

  1 starts   greedy (add the pair that lowers the residual most), FPS, expected
             error and --random random sets; the residual is measured in u and in
             height, dh ~ du / (|h| + |h_gt|)
  2 swaps    move one pair at a time on that residual until none helps
  3 polish   the best --keep sets: try each handle's --short best alternatives
             on the TRUE score, evaluate.py's oracle depth error, and take the
             best move, until none helps
The result is the best set FOUND: the true optimum can only be lower.

  python scripts/reference_placement.py place --shape lime [--method P2]   # handles/ref_<method>_k<k>.json
  python scripts/reference_placement.py test  --shape lime
  python sds/evaluate.py evaluate --shape lime --out results/lime_ref.csv \\
      --handles handles/ref_P3_k4 handles/ref_P3_k8 handles/ref_P3_k16
"""
import argparse
import sys
import time

import numpy as np

from common import ROOT, TARGETS, read_json
from expected_error_placement import FrontSheet, write_set
from greedy_placement import mirror_map

sys.path.insert(0, str(ROOT / "sds"))
import evaluate as E  # noqa: E402


class Reference:
    def __init__(self, shape, u_target=None, method="P3"):
        self.shape, self.sheet = shape, FrontSheet(shape)
        s, C = self.sheet.scene, self.sheet.patterns(method)
        self.scene, self.C, self.cand = s, C, self.sheet.cand
        self.perm = mirror_map(s)
        self.sides = (self.sheet.F, self.perm[self.sheet.F])
        if u_target is None:
            t = E.Target(shape)
            self.thick = t.max_thickness
            self.h_gt, self.valid = E.gt_heights(s, t, E.z_offset(t)[0])
            self.u_gt = E.to_u(np.where(self.valid, self.h_gt, 0.0))
        else:
            self.u_gt, self.valid = u_target, ~s.is_fixed
            self.h_gt, self.thick = np.sign(u_target) * np.sqrt(np.abs(u_target)), 1.0
        self.memo = {}
        self.fits = {}
        for name in ("u", "height"):
            both = []
            for I in self.sides:
                w = s.M[I] * self.valid[I]
                if name == "height":
                    h = np.abs(s.h0[I]) + np.abs(np.where(self.valid[I], self.h_gt[I], 0))
                    w = w / np.maximum(h, 0.1 * h.max()) ** 2
                sw = np.sqrt(w)
                both.append((sw[:, None] * C, sw * (self.u_gt[I] - s.u0[I])))
            self.fits[name] = both

    def gains(self, fit, S):
        """Drop of the squared residual when each candidate joins S."""
        total = np.zeros(len(self.cand))
        for X, y in self.fits[fit]:
            C = X[:, self.cand]
            size = (C * C).sum(0)
            if S:
                Q = np.linalg.qr(X[:, S])[0]
                C, y = C - Q @ (Q.T @ C), y - Q @ (Q.T @ y)
            left = (C * C).sum(0)
            ok = left > 1e-9 * size
            total += np.where(ok, (C.T @ y) ** 2 / np.where(ok, left, 1), 0)
        return total

    def residual(self, fit, S):
        r = 0.0
        for X, y in self.fits[fit]:
            r += float(((y - X[:, S] @ np.linalg.lstsq(X[:, S], y, rcond=None)[0]) ** 2).sum())
        return r

    def greedy(self, fit, k):
        S = []
        for _ in range(k):
            S.append(int(self.cand[np.argmax(self.gains(fit, S))]))
        return S

    def swap(self, fit, S):
        S, total = list(S), sum(float(y @ y) for _, y in self.fits[fit])
        for _ in range(60):
            moved = False
            for i in range(len(S)):
                g = self.gains(fit, S[:i] + S[i + 1:])
                j = int(np.argmax(g))
                if g[j] > g[np.searchsorted(self.cand, S[i])] + 1e-7 * total:
                    S[i], moved = int(self.cand[j]), True
            if not moved:
                break
        return S

    def score(self, S):
        """evaluate.py's oracle depth error (px) for these positions."""
        key = tuple(sorted(S))
        if key not in self.memo:
            k, Dk = len(key), np.linalg.solve(self.C[np.ix_(key, key)].T, self.C[:, list(key)].T).T
            D = np.zeros((self.scene.n, 2 * k))
            D[self.sides[0], :k], D[self.sides[1], k:] = Dk, Dk
            v = np.r_[self.sides[0][list(key)], self.sides[1][list(key)]]
            r = E.oracle(D, self.scene.u0, self.u_gt, self.scene.M, self.valid, v, gn_steps=5, h_gt=self.h_gt)[0]
            u = np.maximum(np.sign(self.scene.u0) * (self.scene.u0 + D @ r), 1e-6)
            h = np.where(self.scene.is_fixed, 0, np.sign(self.scene.u0) * np.sqrt(u))
            self.memo[key] = E.depth_error(self.scene, h, self.h_gt, self.valid, self.thick)["mean_px"]
        return self.memo[key]

    def polish(self, S, short):
        S, e = list(S), self.score(S)
        while True:
            best = (e - 1e-3, None)
            for i in range(len(S)):
                rest = S[:i] + S[i + 1:]
                tries = set()
                for fit in self.fits:
                    tries |= set(self.cand[np.argsort(-self.gains(fit, rest))[:short]].tolist())
                P = self.scene.V_input[self.sides[0]][:, :2]  # and its neighbours
                tries |= set(self.cand[np.argsort(((P[self.cand] - P[S[i]]) ** 2).sum(1))[1:9]].tolist())
                for v in tries - set(S):
                    x = self.score(rest + [v])
                    if x < best[0]:
                        best = (x, rest + [v])
            if best[1] is None:
                return S, e
            e, S = best


def load(ref, name):
    d = read_json(TARGETS / ref.shape / "handles" / f"{name}.json")
    return ref.sheet.local([h["vertex"] for h in d["handles"]])


def cmd_place(args):
    ref = Reference(args.shape, method=args.method)
    rng = np.random.default_rng(0)
    for k in args.k:
        t0 = time.time()
        fps, ee = load(ref, f"fps_k{k}"), load(ref, f"ee_k{k}")
        raw = [rng.choice(ref.cand, k, replace=False).tolist() for _ in range(args.random)]
        sets = [fps, ee]
        for fit in ref.fits:
            g = ref.greedy(fit, k)
            sets += [g] + [ref.swap(fit, S) for S in [g, fps, ee] + raw]
        sets = list({tuple(sorted(S)): S for S in sets}.values())
        sets.sort(key=ref.score)
        ends = sorted((ref.polish(S, args.short) for S in sets[:args.keep]), key=lambda x: x[1])
        write_set(ref.sheet, ref.perm, ends[0][0], TARGETS / args.shape / "handles" / f"ref_{args.method}_k{k}.json")
        print(f"{args.shape:12s} {args.method} k={k:2d}: FPS {ref.score(fps):6.3f}  EE {ref.score(ee):6.3f}  before polish {ref.score(sets[0]):6.3f}  "
              f"reference {ends[0][1]:6.3f}  (all polished: {' '.join(f'{e:.2f}' for _, e in ends)})  {time.time() - t0:.0f}s", flush=True)


def cmd_test(args):
    """A made-up target that 4 known pairs reach exactly must be recovered, and
    the residual gains must equal the residual computed directly."""
    real = Reference(args.shape, method=args.method)
    true = load(real, "fps_k4")
    f = np.random.default_rng(1).uniform(0.7, 1.4, 8)
    u = real.scene.u0.copy()
    for n, I in enumerate(real.sides):
        Dk = np.linalg.solve(real.C[np.ix_(true, true)].T, real.C[:, true].T).T
        u[I] += Dk @ ((f[4 * n:4 * n + 4] ** 2 - 1) * real.scene.u0[I[true]])
    ref = Reference(args.shape, u, args.method)
    rng, ok = np.random.default_rng(0), True
    for fit in ref.fits:
        base = sum(float(y @ y) for _, y in ref.fits[fit])
        S = load(ref, "ee_k4")
        g, v = ref.gains(fit, S[:3]), int(rng.integers(len(ref.cand)))
        bad = abs(g[v] - (ref.residual(fit, S[:3]) - ref.residual(fit, S[:3] + [int(ref.cand[v])]))) / base
        starts = [ref.greedy(fit, 4)] + [rng.choice(ref.cand, 4, replace=False).tolist() for _ in range(10)]
        ends = [ref.swap(fit, S) for S in starts]
        hits = sum(sorted(S) == sorted(true) for S in ends)
        best = min(ref.residual(fit, S) for S in ends) / base
        ok &= bad < 1e-9 and hits > 0 and best < 1e-9
        print(f"  {fit:6s}: gain formula off by {bad:.1e}; true handles found from {hits} of 11 starts, residual {best:.1e}")
    print(args.shape, "PASS" if ok else "FAIL")
    raise SystemExit(not ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("place", "test"):
        p = sub.add_parser(name)
        p.add_argument("--shape", required=True)
        p.add_argument("--k", type=int, nargs="+", default=[4, 8, 16], help="handles per sheet")
        p.add_argument("--method", choices=["P1", "P2", "P3"], default="P3")
        p.add_argument("--random", type=int, default=10)
        p.add_argument("--keep", type=int, default=5)
        p.add_argument("--short", type=int, default=15)
    args = ap.parse_args()
    {"place": cmd_place, "test": cmd_test}[args.cmd](args)


if __name__ == "__main__":
    main()
