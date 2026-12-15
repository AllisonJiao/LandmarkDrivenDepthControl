"""B5 core: ground-truth heights at our vertices, the z-offset, the oracle.
(Metrics beyond the primary depth error, the CSV and CLIP come on day 6.)

Units.  Scene (sds/scene.py) normalizes lengths by R (h_n = h_px / R) and
u = sgn(h) h^2 by R^2; D is unit-free.  Depth maps (sds/targets.py) are in
canvas px.  Everything below works in normalized units and reports px.

1. GT heights (part_b_final_plan.md §3.2).  For an interior vertex at canvas
   (x, y), sample the GT depth map of its sheet bilinearly -- the front sheet
   (h0 > 0, towards the viewer) from depth_front, the back sheet from
   depth_back -- and subtract the z-offset c:  h_GT = depth(x, y) - c.
   Depth-map pixel (i, j) holds the ray through canvas (j + .5, i + .5).
   A vertex is VALID when all four bilinear neighbours are inside the GT
   silhouette and hit exactly twice (default; over >2-hit pixels the GT
   front is another part, e.g. a flipper).  Outline vertices: 0.

2. z-offset c (§3.3).  Monster Mash puts the outline at z = 0.  From the GT
   alone: the mean of (front + back) / 2 over two-hit pixels within RIM_PX of
   the silhouette boundary, where the two sheets meet.  Never fitted to our
   error (that would favour some methods); never a scale.

3. Oracle (§3.4).  u = u0 + D r; over valid interior vertices with weights
   M (vertex areas):  r* = argmin ||u0 + D r - u_GT||^2_M
                         = (D^T M D)^{-1} D^T M (u_GT - u0).
   Factors f* = sqrt(1 + r*/u0(h)) must be >= F_MIN, so the fit is a BOUNDED
   least squares (best feasible factors); handles at the bound are reported
   (the GT is thinner there than these handles can follow, e.g. a thin fin).
   Optional Gauss-Newton steps refine the fit in h instead of u.
   The oracle's mesh is then SOLVED WITH THE C++ CLI (not u0 + D r*), which
   also cross-checks D.

4. Depth error (primary metric, §3.7): area-weighted RMS of h - h_GT over
   valid interior vertices, per sheet, averaged over the two sheets, in px
   and in % of the GT's max thickness (over two-hit pixels).

Usage:
  python sds/evaluate.py oracle --shape killer_whale --handles fps_k4 fps_k8 fps_k16
  python sds/evaluate.py selftest --shape killer_whale --handles fps_k8
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from common import load_base  # noqa: E402
from handles import HandleSet, Handle, load_handles, resolve_vertices  # noqa: E402
from cpp_bridge import run  # noqa: E402
from results import METHODS  # noqa: E402

TARGETS = os.path.join(ROOT, "targets")
RIM_PX = 3.0  # band inside the silhouette used for the z-offset
F_MIN = 0.05  # smallest oracle factor (clipping)


# --- target --------------------------------------------------------------------

class Target:
    def __init__(self, shape, root=TARGETS):
        d = os.path.join(root, shape)
        self.dir = d
        self.shape = shape
        self.front = np.load(os.path.join(d, "depth_front.npy")).astype(np.float64)
        self.back = np.load(os.path.join(d, "depth_back.npy")).astype(np.float64)
        self.hits = np.load(os.path.join(d, "hits.npy"))
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.mask = self.hits > 0
        # over two-hit pixels: an overlapping part (e.g. a flipper) is not body
        self.max_thickness = float(np.nanmax(np.where(self.hits == 2, self.front - self.back, np.nan)))


def z_offset(t, rim_px=RIM_PX):
    """Mean mid-plane (front + back)/2 over two-hit pixels within rim_px of
    the silhouette boundary (px)."""
    inner = ndimage.distance_transform_edt(t.mask)  # distance to outside
    band = t.mask & (inner <= rim_px) & (t.hits == 2)
    mid = 0.5 * (t.front + t.back)
    return float(np.mean(mid[band])), int(band.sum())


def bilinear(img, x, y):
    """Sample img at canvas points (x, y) (pixel centres at +.5). Returns
    values and a validity mask (all four neighbours finite and inside)."""
    H, W = img.shape
    cx, cy = np.asarray(x) - 0.5, np.asarray(y) - 0.5
    j0, i0 = np.floor(cx).astype(int), np.floor(cy).astype(int)
    a, b = cx - j0, cy - i0
    ok = (j0 >= 0) & (i0 >= 0) & (j0 + 1 < W) & (i0 + 1 < H)
    j0c, i0c = np.clip(j0, 0, W - 2), np.clip(i0, 0, H - 2)
    v00, v01 = img[i0c, j0c], img[i0c, j0c + 1]
    v10, v11 = img[i0c + 1, j0c], img[i0c + 1, j0c + 1]
    val = (1 - b) * ((1 - a) * v00 + a * v01) + b * ((1 - a) * v10 + a * v11)
    ok &= np.isfinite(val)
    return np.where(ok, val, np.nan), ok


def gt_heights(scene, t, c, two_hit_only=True):
    """h_GT per vertex in NORMALIZED units (front > 0, back < 0, outline 0)
    and the validity mask (interior vertices with GT data)."""
    x, y = scene.V_input[:, 0], scene.V_input[:, 1]
    hf, okf = bilinear(t.front, x, y)
    hb, okb = bilinear(t.back, x, y)
    front = scene.h0 > 0
    h_px = np.where(front, hf, hb) - c
    valid = np.where(front, okf, okb) & ~scene.is_fixed
    if two_hit_only:
        h2, ok2 = bilinear((t.hits == 2).astype(float), x, y)
        valid &= ok2 & (h2 > 0.999)
    h_px = np.where(scene.is_fixed, 0.0, h_px)
    return h_px / scene.R, valid


# --- oracle --------------------------------------------------------------------

def to_u(h):
    return np.sign(h) * h ** 2


def oracle(D, u0, u_gt, M, valid, handles, gn_steps=0, h_gt=None):
    """Best FEASIBLE targets r* (k) and factors f* >= F_MIN for these handles:
    bounded weighted least squares (scipy lsq_linear), since f = sqrt(1 + r/u0h)
    needs r/u0h >= F_MIN^2 - 1. gn_steps > 0 refines in h with projected
    Gauss-Newton (needs h_gt). Returns r, f, at_bound (k bools), cond."""
    from scipy.optimize import lsq_linear
    I = np.nonzero(valid)[0]
    Di, sw = D[I], np.sqrt(M[I])
    u0h = u0[handles]
    edge = (F_MIN ** 2 - 1) * u0h  # r at f = F_MIN
    lo = np.where(u0h > 0, edge, -np.inf)
    hi = np.where(u0h > 0, np.inf, edge)
    A = sw[:, None] * Di
    r = lsq_linear(A, sw * (u_gt[I] - u0[I]), bounds=(lo, hi), method="bvls").x
    for _ in range(gn_steps):
        u = u0[I] + Di @ r
        h = np.sign(u) * np.sqrt(np.abs(u))
        J = Di / (2 * np.maximum(np.abs(h), 1e-3 * np.abs(h).max()))[:, None]
        res = h - h_gt[I]
        step = lsq_linear(sw[:, None] * J, -sw * res, bounds=(lo - r, hi - r), method="bvls").x
        r = r + step
    rad = 1 + r / u0h
    at_bound = rad <= F_MIN ** 2 * (1 + 1e-9)
    f = np.sqrt(np.maximum(rad, F_MIN ** 2))
    return r, f, at_bound, float(np.linalg.cond(A.T @ A))


def depth_error(scene, h, h_gt, valid, max_thickness_px):
    """Area-weighted RMS of h - h_GT per sheet (px), their mean, and % of
    the GT's max thickness."""
    out = {}
    for name, sheet in (("front", scene.h0 > 0), ("back", scene.h0 < 0)):
        I = valid & sheet
        w = scene.M[I]
        out[name] = float(np.sqrt(np.sum(w * (h[I] - h_gt[I]) ** 2) / np.sum(w)) * scene.R)
    out["mean_px"] = 0.5 * (out["front"] + out["back"])
    out["pct"] = 100 * out["mean_px"] / max_thickness_px
    return out


# --- loading and solving ---------------------------------------------------------

def load_basis(path):
    """D (n x k) and handle vertex ids from a basis_<method>.json (probed or
    A's --basis export; D stored as columns). Single adapter for A's format."""
    b = json.load(open(path))
    return np.asarray(b["D"]).T, np.asarray(b["handles"], dtype=np.int64)


def with_factors(hs, f):
    return HandleSet(handles=[Handle(vertex=h.vertex, at=h.at, side=h.side, depth=float(x))
                              for h, x in zip(hs.handles, f)],
                     depth_unit="factor", mesh=hs.mesh)


def solve_heights(scene_path, hs, factors, methods):
    """Normalized heights per method from the C++ solver."""
    _, runs = run(scene_path, with_factors(hs, factors), methods)
    out = {}
    for m, res, fields, err in runs:
        out[m] = None if err else fields.h
    return out


def paths(shape, handle_set):
    d = os.path.join(TARGETS, shape)
    return (os.path.join(d, "scene.json"), os.path.join(d, "handles", f"{handle_set}.json"),
            os.path.join(d, "basis", handle_set))


# --- commands --------------------------------------------------------------------

def cmd_oracle(args):
    t = Target(args.shape)
    c, nband = z_offset(t)
    print(f"{args.shape}: z-offset c = {c:.2f} px (from {nband} rim pixels); "
          f"GT max thickness {t.max_thickness:.1f} px")
    rows = []
    for hsname in args.handles:
        scene_path, hpath, bdir = paths(args.shape, hsname)
        scene = load_base(scene_path)
        hs = load_handles(hpath)
        v = resolve_vertices(scene, hs)
        h_gt, valid = gt_heights(scene, t, c + args.dc, two_hit_only=not args.keep_multi_hit)
        u_gt = to_u(np.where(valid, h_gt, 0.0))
        interior = ~scene.is_fixed
        print(f"\n{hsname}: k = {len(v)} ({len(v) // 2}/sheet); valid interior vertices "
              f"{valid.sum()}/{interior.sum()} ({100 * valid.sum() / interior.sum():.1f}%)")
        e_def = depth_error(scene, scene.h0, h_gt, valid, t.max_thickness)
        print(f"  default: depth error {e_def['mean_px']:.2f} px ({e_def['pct']:.2f}%)"
              f"  [front {e_def['front']:.2f}, back {e_def['back']:.2f}]")
        for m in args.methods:
            D, hv = load_basis(os.path.join(bdir, f"basis_{m}.json"))
            assert np.array_equal(hv, v), "basis handles differ from the handle file"
            r, f, clipped, cond = oracle(D, scene.u0, u_gt, scene.M, valid, v, gn_steps=args.gn, h_gt=h_gt)
            h_lin = np.sign(u := scene.u0 + D @ ((f ** 2 - 1) * scene.u0[v])) * np.sqrt(np.abs(u))
            h_cli = solve_heights(scene_path, hs, f, [m])[m]
            if h_cli is None:
                print(f"  {m}: C++ solve failed")
                continue
            e = depth_error(scene, h_cli, h_gt, valid, t.max_thickness)
            gap = np.abs(h_cli - h_lin)[~scene.is_fixed].max() * scene.R
            rows.append(dict(handles=hsname, method=m, k=len(v), E_default=e_def["mean_px"],
                             E_oracle=e["mean_px"], pct=e["pct"], f=f.tolist(),
                             at_bound=int(clipped.sum()), cond=cond))
            print(f"  {m}: oracle {e['mean_px']:.2f} px ({e['pct']:.2f}%)  [front {e['front']:.2f}, "
                  f"back {e['back']:.2f}]  f in [{f.min():.2f}, {f.max():.2f}]  at f_min {clipped.sum()}  "
                  f"cond {cond:.1e}  |CLI - D|max {gap:.1e} px")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(dict(shape=args.shape, c=c, dc=args.dc, gn=args.gn, rows=rows), open(args.out, "w"), indent=1)
        print(f"\n-> {args.out}")


def cmd_selftest(args):
    """Known-answer tests on the shape's own traced mesh as the 'GT':
    (a) default heights: c ~ 0, oracle f* ~ 1, error ~ interpolation;
    (b) random factors on the handles (per method): oracle recovers them.
    The GT depth maps are ray-cast from our mesh in the same canvas frame, so
    this exercises sampling, the z-offset, the oracle and the CLI re-solve."""
    import trimesh
    from targets import cast, W, H

    scene_path, hpath, bdir = paths(args.shape, args.handles[0])
    scene = load_base(scene_path)
    hs = load_handles(hpath)
    v = resolve_vertices(scene, hs)
    rng = np.random.default_rng(0)

    def target_from_heights(h_norm, z_shift=7.3):
        V = scene.V_input.copy()
        V[:, 2] = h_norm * scene.R
        mesh_px = trimesh.Trimesh(np.c_[V[:, 0] - W / 2, H / 2 - V[:, 1], V[:, 2] + z_shift], scene.F, process=False)
        (c0, r0), (c1, r1) = np.floor(V[:, :2].min(0)) - 2, np.ceil(V[:, :2].max(0)) + 2
        rr, cc = np.mgrid[int(r0):int(r1), int(c0):int(c1)]
        hits, zf, zb, _ = cast(mesh_px, rr.ravel().astype(float), cc.ravel().astype(float))
        t = Target.__new__(Target)
        t.shape, t.hits = "selftest", np.zeros((H, W), np.int32)
        t.front, t.back = np.full((H, W), np.nan), np.full((H, W), np.nan)
        t.hits[rr, cc] = hits.reshape(rr.shape)
        t.front[rr, cc], t.back[rr, cc] = zf.reshape(rr.shape), zb.reshape(rr.shape)
        t.mask = t.hits > 0
        t.max_thickness = float(np.nanmax(t.front - t.back))
        return t, z_shift

    print("(a) default inflation as GT (z shifted by +7.3 px)")
    t, zs = target_from_heights(scene.h0)
    c, _ = z_offset(t)
    h_gt, valid = gt_heights(scene, t, c)
    print(f"  c = {c:.3f} px (true {zs}); valid interior {valid[~scene.is_fixed].mean():.3f}; "
          f"|h_GT - h0| max {np.nanmax(np.abs(h_gt - scene.h0)[valid]) * scene.R:.3f} px")
    for m in args.methods:
        D, _ = load_basis(os.path.join(bdir, f"basis_{m}.json"))
        _, f, _, _ = oracle(D, scene.u0, to_u(np.where(valid, h_gt, 0)), scene.M, valid, v)
        print(f"  {m}: |f* - 1| max {np.abs(f - 1).max():.4f}")

    print("(b) random factors in [0.7, 1.4] solved by the CLI as GT")
    f_true = rng.uniform(0.7, 1.4, len(v))
    h_true = solve_heights(scene_path, hs, f_true, args.methods)
    for m in args.methods:
        t, zs = target_from_heights(h_true[m])
        c, _ = z_offset(t)
        h_gt, valid = gt_heights(scene, t, c)
        D, _ = load_basis(os.path.join(bdir, f"basis_{m}.json"))
        _, f, _, _ = oracle(D, scene.u0, to_u(np.where(valid, h_gt, 0)), scene.M, valid, v)
        h_cli = solve_heights(scene_path, hs, f, [m])[m]
        e = depth_error(scene, h_cli, h_gt, valid, t.max_thickness)
        e_def = depth_error(scene, scene.h0, h_gt, valid, t.max_thickness)
        print(f"  {m}: c = {c:.3f} px; |f* - f_true| max {np.abs(f - f_true).max():.4f}; "
              f"depth error default {e_def['mean_px']:.2f} px -> oracle {e['mean_px']:.3f} px")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("oracle", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--shape", required=True)
        p.add_argument("--handles", nargs="+", required=True, help="handle set names, e.g. fps_k8")
        p.add_argument("--methods", nargs="+", default=list(METHODS))
    o = sub.choices["oracle"]
    o.add_argument("--gn", type=int, default=0, help="Gauss-Newton steps in h")
    o.add_argument("--dc", type=float, default=0.0, help="add to the z-offset (sensitivity)")
    o.add_argument("--keep-multi-hit", action="store_true",
                   help="keep vertices over >2-hit pixels (default: dropped; their GT front is another part)")
    o.add_argument("--out", help="write the rows as JSON")
    args = ap.parse_args()
    {"oracle": cmd_oracle, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
