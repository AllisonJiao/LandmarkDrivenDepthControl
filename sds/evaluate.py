"""B5: ground-truth heights at our vertices, the z-offset, the oracle, the
metrics and the results CSV. (CLIP score comes on day 8.)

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

5. Shape metrics (§3.7), both meshes in canvas px with the GT shifted by -c:
   Chamfer    mean nearest-surface distance, both directions averaged, 20k
              area-uniform samples per mesh (fixed seed); px and % of the
              GT bounding-box diagonal
   volume     volume(ours) / volume(GT); ours is a two-sided height field,
              integrated exactly per triangle (sum of xy-area x |mean h|)
   side IoU   orthographic masks in the x-z plane (looking along canvas y);
              the x-y IoU is ~1 by construction (we traced the outline)
   gap closed (E_default - E_X) / (E_default - E_oracle), E = depth error;
              NaN when E_default - E_oracle < GAP_MIN_PX (not meaningful)
   Chamfer, volume and side IoU use the WHOLE GT mesh (flippers included);
   the depth error uses only valid vertices.

Usage:
Handle sets are named by their path in targets/<shape>/ without .json:
handles/fps_k4, handles/fps_k8, handles/fps_k16 (FPS), handles/manual,
handles/opt_P2_k8 (greedy, oracle only).
The solver settings (G2/P2 radius, weight) come from Part A's run config
(common.solver_settings(), sds/configs/default_handles.json), the same as the
SDS runs; response matrices come from landmark_cli --basis (A1) and are cached
in targets/<shape>/basis/, rebuilt when the settings, handles, scene or
CLI build change (get_basis).

Usage:
  python sds/evaluate.py oracle   --shape killer_whale --handles handles/fps_k4 handles/fps_k8 handles/fps_k16
  python sds/evaluate.py evaluate --shape killer_whale --handles handles/fps_k4 handles/fps_k8 handles/fps_k16
          [--runs sds/runs/killer_whale]   (default: that folder if it exists)
  python sds/evaluate.py selftest --shape killer_whale --handles handles/fps_k8
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from common import TARGETS as _TARGETS, bridge_kwargs, load_base, solver_settings  # noqa: E402
from handles import HandleSet, Handle, load_handles, resolve_vertices  # noqa: E402
import cpp_bridge  # noqa: E402
from results import METHODS  # noqa: E402
from local_metrics import LocalMetrics  # noqa: E402

TARGETS = str(_TARGETS)  # targets/ at the repository root
RUNS = os.path.join(HERE, "runs")  # Part A's runs_dir (sds/configs/experiments.json)
RIM_PX = 3.0  # band inside the silhouette used for the z-offset
F_MIN = 0.05  # smallest oracle factor (clipping)
GAP_MIN_PX = 0.5  # gap closed is undefined below this default-oracle difference
N_SAMPLES = 20000  # Chamfer samples per mesh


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
        self._mesh = None

    @property
    def mesh_px(self):
        """The GT mesh in the canvas frame of meta.json (x, y canvas px, y
        down; z px towards the viewer, before the z-offset)."""
        if self._mesh is None:
            import trimesh
            m = self.meta
            mesh = trimesh.load(os.path.join(self.dir, m["mesh"]), force="mesh", process=False)
            R, s, ctr = np.asarray(m["R"]), m["scale_px_per_unit"], np.asarray(m["center"])
            W, H = m["image_size"]
            p = (mesh.vertices - ctr) @ R.T
            V = np.c_[W / 2 + s * p[:, 0], H / 2 - s * p[:, 1], s * p[:, 2]]
            self._mesh = trimesh.Trimesh(V, mesh.faces, process=False)
        return self._mesh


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


# --- shape metrics ---------------------------------------------------------------

def our_mesh(scene, h):
    """Our closed mesh (both sheets) in canvas px: (x, y, h)."""
    import trimesh
    return trimesh.Trimesh(np.c_[scene.V_input[:, :2], h * scene.R], scene.F, process=False)


def gt_mesh(t, c):
    m = t.mesh_px.copy()
    m.vertices = m.vertices - [0.0, 0.0, c]
    return m


def height_field_volume(scene, h):
    """Exact volume of our piecewise-linear two-sided height field, px^3."""
    P = scene.V_input[:, :2]
    a, b, cc = (P[scene.F[:, i]] for i in range(3))
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (cc[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (cc[:, 0] - a[:, 0]))
    return float(np.sum(area * np.abs(h[scene.F].mean(1))) * scene.R)


def chamfer(a, b, n=N_SAMPLES, seed=0):
    """Symmetric Chamfer distance, point-to-SURFACE: mean distance from n
    area-uniform samples of a to the surface of b, and vice versa, averaged.
    (Point-to-point between two sample sets has a floor of ~2 px at 20k
    samples even for identical meshes.)"""
    import trimesh
    pa = trimesh.sample.sample_surface(a, n, seed=seed)[0]
    pb = trimesh.sample.sample_surface(b, n, seed=seed + 1)[0]
    da = trimesh.proximity.closest_point(b, pa)[1]
    db = trimesh.proximity.closest_point(a, pb)[1]
    return 0.5 * (float(da.mean()) + float(db.mean()))


def side_mask(mesh, W=1000, Hz=800):
    """Orthographic x-z mask (looking along canvas y), 1 px per pixel, z up,
    z = 0 at row Hz/2."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (W, Hz), 0)
    dr = ImageDraw.Draw(img)
    X, Z = mesh.vertices[:, 0], Hz / 2 - mesh.vertices[:, 2]
    for f in mesh.faces:
        dr.polygon([(X[k], Z[k]) for k in f], fill=1)
    return np.asarray(img, bool)


class GTShape:
    """Per-target cache of what the shape metrics need from the GT."""

    def __init__(self, t, c):
        self.mesh = gt_mesh(t, c)
        self.volume = abs(float(self.mesh.volume))
        self.diag = float(np.linalg.norm(self.mesh.extents))
        self.side = side_mask(self.mesh)


def shape_metrics(scene, h, g):
    ours = our_mesh(scene, h)
    ch = chamfer(ours, g.mesh)
    side = side_mask(ours)
    return dict(chamfer_px=ch, chamfer_pct=100 * ch / g.diag,
                volume_ratio=height_field_volume(scene, h) / g.volume,
                side_iou=float((side & g.side).sum() / max(1, (side | g.side).sum())))


def gap_closed(e_default, e_x, e_oracle):
    d = e_default - e_oracle
    return float("nan") if d < GAP_MIN_PX else (e_default - e_x) / d


# --- loading and solving ---------------------------------------------------------

def load_basis(path):
    """D (n x k) and handle vertex ids from a basis_<method>.json in the
    final_task_division.md §6 format (A's landmark_cli --basis): D as k
    columns of n values. Single adapter for A's format."""
    b = json.load(open(path))
    D = np.asarray(b["D"], dtype=np.float64).reshape(b["k"], b["n"]).T
    return D, np.asarray(b["handles"], dtype=np.int64)


def _file_sha(path):
    import hashlib
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def get_basis(shape, hsname, methods, settings=None):
    """{method: (D, handle vertex ids)} for a handle set under the current
    solver settings, from landmark_cli --basis (cpp_bridge.basis), cached in
    targets/<shape>/basis/<set>/basis_<method>.npz. A cached matrix is
    used only if its handles, settings, scene and CLI build all match."""
    settings = settings or solver_settings()
    scene_path, hpath, bdir = paths(shape, hsname)
    scene = load_base(scene_path)
    v = resolve_vertices(scene, load_handles(hpath))
    stamp = dict(handles=[int(x) for x in v], scene_sha256=_file_sha(scene_path),
                 cli_mtime=int(os.path.getmtime(cpp_bridge.CLI)), **settings)
    out, missing = {}, []
    for m in methods:
        f = os.path.join(bdir, f"basis_{m}.npz")
        if os.path.exists(f):
            z = np.load(f)
            if json.loads(str(z["stamp"])) == stamp:
                out[m] = (z["D"], v)
                continue
        missing.append(m)
    if missing:
        B = cpp_bridge.basis(scene_path, load_handles(hpath), missing, **bridge_kwargs(settings))
        os.makedirs(bdir, exist_ok=True)
        for m, (D, ids) in B.items():
            assert np.array_equal(ids, v)
            np.savez(os.path.join(bdir, f"basis_{m}.npz"), D=D, stamp=json.dumps(stamp))
            out[m] = (D, v)
    return out


def load_run(path):
    """A's run record (final_task_division.md §6, written by run_sds.py) ->
    dict(method, handles (vertex ids), seed, factors, radius_px, weight,
    prompt). Runs are matched to handle sets by their vertex list, not by the
    handle file name. Single adapter for A's format."""
    r = json.load(open(path))
    return dict(method=r["method"], handles=[int(x) for x in (r.get("handles") or [])],
                seed=r.get("seed", ""), factors=np.asarray(r["factors"], float),
                radius_px=r.get("radius_px"), radius_edges=r.get("radius_edges"),
                weight=r.get("weight"), prompt=r.get("prompt", ""), path=path,
                handle_file=r.get("handle_file"))


def run_matches(run_rec, v, settings):
    """A run belongs to a handle set if its handles are the set's vertices; it
    is comparable only if it used the evaluation's solver settings."""
    if run_rec["handles"] != [int(x) for x in v]:
        return False, None
    if settings["radius_px"] is not None:  # radius fixed in canvas pixels
        want, got, name = settings["radius_px"], run_rec["radius_px"], "radius_px"
    else:  # radius in mean edge lengths
        want, got, name = settings["radius"], run_rec["radius_edges"], "radius_edges"
    if got is None or abs(float(got) - want) > 1e-6:
        return True, f"{name} {got} != {want}"
    if (run_rec["weight"] or None) != (settings["weight"] or None):
        return True, f"weight {run_rec['weight']} != {settings['weight']}"
    return True, None


def with_factors(hs, f):
    return HandleSet(handles=[Handle(vertex=h.vertex, at=h.at, side=h.side, depth=float(x))
                              for h, x in zip(hs.handles, f)],
                     depth_unit="factor", mesh=hs.mesh)


def solve_heights(scene_path, hs, factors, methods, settings=None):
    """Normalized heights per method from the C++ solver."""
    settings = settings or solver_settings()
    _, runs = cpp_bridge.run(scene_path, with_factors(hs, factors), methods, **bridge_kwargs(settings))
    out = {}
    for m, res, fields, err in runs:
        out[m] = None if err else fields.h
    return out


def paths(shape, handle_set):
    """scene, handle file and basis cache folder of a handle set, named by its
    path in the shape folder without .json (e.g. handles/fps_k8, handles/opt_P2_k8)."""
    d = os.path.join(TARGETS, shape)
    if not os.path.exists(os.path.join(d, f"{handle_set}.json")) and \
            os.path.exists(os.path.join(d, "handles", f"{handle_set}.json")):
        handle_set = f"handles/{handle_set}"  # A's experiment-file names (fps_k8)
    return (os.path.join(d, "scene.json"), os.path.join(d, f"{handle_set}.json"),
            os.path.join(d, "basis", handle_set.replace("/", "__")))


# --- commands --------------------------------------------------------------------

def cmd_oracle(args):
    t = Target(args.shape)
    c, nband = z_offset(t)
    print(f"{args.shape}: z-offset c = {c:.2f} px (from {nband} rim pixels); "
          f"GT max thickness {t.max_thickness:.1f} px")
    settings = solver_settings()
    print(f"solver settings (sds/configs/default_handles.json): {settings}")
    rows = []
    for hsname in args.handles:
        scene_path, hpath, bdir = paths(args.shape, hsname)
        bases = get_basis(args.shape, hsname, args.methods, settings)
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
            D, hv = bases[m]
            assert np.array_equal(hv, v), "basis handles differ from the handle file"
            r, f, clipped, cond = oracle(D, scene.u0, u_gt, scene.M, valid, v, gn_steps=args.gn, h_gt=h_gt)
            h_lin = np.sign(u := scene.u0 + D @ ((f ** 2 - 1) * scene.u0[v])) * np.sqrt(np.abs(u))
            h_cli = solve_heights(scene_path, hs, f, [m], settings)[m]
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


CSV_FIELDS = ["shape", "handles", "k", "method", "condition", "seed", "c_px", "valid_frac",
              "depth_px", "depth_front_px", "depth_back_px", "depth_pct", "gap_closed",
              "chamfer_px", "chamfer_pct", "volume_ratio", "side_iou",
              "f_min", "f_max", "at_bound", "factors", "source",
              "relief_rmse_px", "normal_mae_deg", "relief_n", "normal_n"]


def evaluate_rows(shape, handle_sets, methods, gn=5, dc=0.0, runs=(), keep_multi_hit=False, log=print,
                  settings=None):
    """Rows for default / oracle (and SDS runs) per handle set and method."""
    settings = settings or solver_settings()
    t = Target(shape)
    c = z_offset(t)[0] + dc
    g = GTShape(t, c)
    rows = []
    for hsname in handle_sets:
        scene_path, hpath, bdir = paths(shape, hsname)
        bases = get_basis(shape, hsname, methods, settings)
        scene = load_base(scene_path)
        hs = load_handles(hpath)
        v = resolve_vertices(scene, hs)
        h_gt, valid = gt_heights(scene, t, c, two_hit_only=not keep_multi_hit)
        u_gt = to_u(np.where(valid, h_gt, 0.0))
        vf = float(valid.sum() / (~scene.is_fixed).sum())
        local = LocalMetrics(scene, h_gt, valid, v)

        def row(method, cond, h, f, seed="", at_bound=0, source=""):
            e = depth_error(scene, h, h_gt, valid, t.max_thickness)
            r = dict(shape=shape, handles=hsname, k=len(v), method=method, condition=cond, seed=seed,
                     c_px=c, valid_frac=vf, depth_px=e["mean_px"], depth_front_px=e["front"],
                     depth_back_px=e["back"], depth_pct=e["pct"],
                     f_min=float(np.min(f)), f_max=float(np.max(f)), at_bound=int(at_bound),
                     factors=json.dumps([round(float(x), 5) for x in f]), source=source)
            r.update(shape_metrics(scene, h, g))
            r.update(local.summarize(local.details(h)))
            return r

        default = row("-", "default", scene.h0, np.ones(len(v)))
        for m in methods:
            D, hv = bases[m]
            assert np.array_equal(hv, v), "basis handles differ from the handle file"
            _, f, at_b, _ = oracle(D, scene.u0, u_gt, scene.M, valid, v, gn_steps=gn, h_gt=h_gt)
            h = solve_heights(scene_path, hs, f, [m], settings)[m]
            orc = row(m, "oracle", h, f, at_bound=at_b.sum(), source=f"gn={gn}")
            d = dict(default, method=m)
            d["gap_closed"], orc["gap_closed"] = 0.0, gap_closed(d["depth_px"], orc["depth_px"], orc["depth_px"])
            rows += [d, orc]
            log(f"{hsname:8s} {m}: default {d['depth_px']:6.2f} px -> oracle {orc['depth_px']:6.2f} px | "
                f"chamfer {d['chamfer_px']:.2f} -> {orc['chamfer_px']:.2f} px | volume {d['volume_ratio']:.3f} -> "
                f"{orc['volume_ratio']:.3f} | side IoU {d['side_iou']:.3f} -> {orc['side_iou']:.3f}")
            for run_rec in [r for r in runs if r["method"] == m]:
                ours, problem = run_matches(run_rec, v, settings)
                if not ours:
                    continue
                if problem:
                    log(f"  skip {run_rec['path']}: {problem} (not comparable with this evaluation)")
                    continue
                f_run = run_rec["factors"]
                h = solve_heights(scene_path, hs, f_run, [m], settings)[m]
                sr = row(m, "sds", h, f_run, seed=run_rec["seed"], source=run_rec["path"])
                sr["gap_closed"] = gap_closed(d["depth_px"], sr["depth_px"], orc["depth_px"])
                rows.append(sr)
                log(f"  sds seed {run_rec['seed']}: {sr['depth_px']:.2f} px, gap closed {sr['gap_closed']:.2f}")
    return rows


def write_csv(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items() if k in CSV_FIELDS})


def cmd_evaluate(args):
    runs = []
    runs_dir = args.runs or os.path.join(RUNS, args.shape)
    if os.path.isdir(runs_dir):
        runs = [load_run(p) for p in sorted(glob.glob(os.path.join(runs_dir, "*", "run.json")))]
        runs = [r for r in runs if r["method"]]  # pressure-mode runs have no method
        print(f"{len(runs)} handle-mode SDS run records in {runs_dir}")
    rows = evaluate_rows(args.shape, args.handles, args.methods, gn=args.gn, dc=args.dc, runs=runs,
                         keep_multi_hit=args.keep_multi_hit)
    out = args.out or os.path.join(ROOT, "results", f"{args.shape}.csv")
    write_csv(rows, out)
    print(f"-> {out} ({len(rows)} rows)")


def cmd_selftest(args):
    """Known-answer tests on the shape's own traced mesh as the 'GT':
    (a) default heights: c ~ 0, oracle f* ~ 1, error ~ interpolation;
    (b) random factors on the handles (per method): oracle recovers them.
    The GT depth maps are ray-cast from our mesh in the same canvas frame, so
    this exercises sampling, the z-offset, the oracle and the CLI re-solve."""
    import trimesh
    from targets import cast, W, H

    scene_path, hpath, bdir = paths(args.shape, args.handles[0])
    settings = solver_settings()
    bases = get_basis(args.shape, args.handles[0], args.methods, settings)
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
        t._mesh = mesh_px.copy()
        t._mesh.vertices = np.c_[V[:, :2], V[:, 2] + z_shift]  # canvas frame
        return t, z_shift

    print("(a) default inflation as GT (z shifted by +7.3 px)")
    t, zs = target_from_heights(scene.h0)
    c, _ = z_offset(t)
    h_gt, valid = gt_heights(scene, t, c)
    print(f"  c = {c:.3f} px (true {zs}); valid interior {valid[~scene.is_fixed].mean():.3f}; "
          f"|h_GT - h0| max {np.nanmax(np.abs(h_gt - scene.h0)[valid]) * scene.R:.3f} px")
    sm = shape_metrics(scene, scene.h0, GTShape(t, c))
    print(f"  identical meshes: chamfer {sm['chamfer_px']:.3f} px (should be ~0), "
          f"volume ratio {sm['volume_ratio']:.5f}, side IoU {sm['side_iou']:.4f}")
    for m in args.methods:
        D, _ = bases[m]
        _, f, _, _ = oracle(D, scene.u0, to_u(np.where(valid, h_gt, 0)), scene.M, valid, v)
        print(f"  {m}: |f* - 1| max {np.abs(f - 1).max():.4f}")

    print("(b) random factors in [0.7, 1.4] solved by the CLI as GT")
    f_true = rng.uniform(0.7, 1.4, len(v))
    h_true = solve_heights(scene_path, hs, f_true, args.methods, settings)
    for m in args.methods:
        t, zs = target_from_heights(h_true[m])
        c, _ = z_offset(t)
        h_gt, valid = gt_heights(scene, t, c)
        D, _ = bases[m]
        _, f, _, _ = oracle(D, scene.u0, to_u(np.where(valid, h_gt, 0)), scene.M, valid, v)
        h_cli = solve_heights(scene_path, hs, f, [m], settings)[m]
        e = depth_error(scene, h_cli, h_gt, valid, t.max_thickness)
        e_def = depth_error(scene, scene.h0, h_gt, valid, t.max_thickness)
        g = GTShape(t, c)
        sm, sd = shape_metrics(scene, h_cli, g), shape_metrics(scene, scene.h0, g)
        print(f"  {m}: c = {c:.3f} px; |f* - f_true| max {np.abs(f - f_true).max():.4f}; "
              f"depth {e_def['mean_px']:.2f} -> {e['mean_px']:.3f} px; "
              f"chamfer {sd['chamfer_px']:.2f} -> {sm['chamfer_px']:.3f} px; "
              f"volume {sd['volume_ratio']:.4f} -> {sm['volume_ratio']:.4f}; "
              f"side IoU {sd['side_iou']:.3f} -> {sm['side_iou']:.3f}; "
              f"gap closed (oracle as X) {gap_closed(e_def['mean_px'], e['mean_px'], e['mean_px']):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("oracle", "evaluate", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--shape", required=True)
        p.add_argument("--handles", nargs="+", required=True, help="handle set names, e.g. handles/fps_k8 handles/opt_P2_k8")
        p.add_argument("--methods", nargs="+", default=list(METHODS))
    o = sub.choices["oracle"]
    o.add_argument("--gn", type=int, default=0, help="Gauss-Newton steps in h")
    o.add_argument("--dc", type=float, default=0.0, help="add to the z-offset (sensitivity)")
    o.add_argument("--keep-multi-hit", action="store_true",
                   help="keep vertices over >2-hit pixels (default: dropped; their GT front is another part)")
    o.add_argument("--out", help="write the rows as JSON")
    e = sub.choices["evaluate"]
    e.add_argument("--gn", type=int, default=5, help="Gauss-Newton steps in h for the oracle")
    e.add_argument("--dc", type=float, default=0.0, help="add to the z-offset (sensitivity)")
    e.add_argument("--keep-multi-hit", action="store_true")
    e.add_argument("--runs", help="folder of SDS runs <runs>/<name>/run.json (default: sds/runs/<shape>)")
    e.add_argument("--out", help="default: results/<shape>.csv")
    args = ap.parse_args()
    {"oracle": cmd_oracle, "evaluate": cmd_evaluate, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
