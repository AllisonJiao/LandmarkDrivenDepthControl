"""B1: clean and screen candidate ground-truth meshes.

For each input mesh (obj/stl/ply/gltf/glb):
  1. merge vertices by position (UV/normal seams split them in most downloads),
     keep the largest connected part, report watertightness;
  2. for each view axis x, y, z, cast an orthographic grid of rays along the axis
     and report
       two_hit       fraction of silhouette pixels hit exactly twice (want ~1;
                     >2 hits = an overlapping part, e.g. a fin over the body),
       midplane_std  std of the front/back mid-plane / max thickness (want ~0:
                     planar outline),
       asym          mean |front half-thickness - back half-thickness| / max
                     thickness (want ~0: front/back mirror symmetry);
  3. save a 3x3 panel per mesh (hits, thickness, mid-plane per axis) and
     screen.json.

With --export DIR, the cleaned mesh is written to DIR/mesh.obj (one input only).

Usage:
  python scripts/screen_shapes.py MESH [MESH ...] --out OUT_DIR
  python scripts/screen_shapes.py RAW.gltf --out sds/targets/_screen --export sds/targets/avocado
  (for a multi-mesh gltf, pick one geometry with MESH#i)
"""
import argparse
import json
import os

import numpy as np
import trimesh
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AXES = "xyz"


def load_clean(spec):
    """Load `path` or `path#i` and return (cleaned single-part mesh, n_parts_before)."""
    path, _, idx = spec.partition("#")
    if path.lower().endswith((".gltf", ".glb")):
        geoms = trimesh.load(path, force="scene", skip_materials=True).dump()
        if len(geoms) > 1 and not idx:
            raise SystemExit(f"{path} has {len(geoms)} meshes; pick one with {path}#i")
        m = geoms[int(idx or 0)]
    else:
        m = trimesh.load(path, force="mesh", process=False)
    m = trimesh.Trimesh(m.vertices, m.faces, process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    return max(parts, key=lambda p: len(p.faces)), len(parts)


def screen_axis(m, axis, N=160):
    m = m.copy()
    m.apply_translation(-m.bounds.mean(0))
    m.apply_scale(1.0 / m.extents.max())
    a = [i for i in range(3) if i != axis]
    pad = 0.02
    xs = np.linspace(m.bounds[0, a[0]] - pad, m.bounds[1, a[0]] + pad, N)
    ys = np.linspace(m.bounds[0, a[1]] - pad, m.bounds[1, a[1]] + pad, N)
    X, Y = np.meshgrid(xs, ys)
    org = np.zeros((X.size, 3))
    org[:, a[0]], org[:, a[1]] = X.ravel(), Y.ravel()
    org[:, axis] = m.bounds[0, axis] - 1.0
    d = np.zeros(3)
    d[axis] = 1.0
    loc, ri, _ = m.ray.intersects_location(org, np.tile(d, (len(org), 1)), multiple_hits=True)
    hits = np.bincount(ri, minlength=len(org))
    z = loc[:, axis]
    zmin = np.full(len(org), np.nan)
    zmax = np.full(len(org), np.nan)
    np.fmin.at(zmin, ri, z)
    np.fmax.at(zmax, ri, z)
    inside = hits > 0
    thick, mid = zmax - zmin, 0.5 * (zmax + zmin)
    T, c = np.nanmax(thick), np.nanmedian(mid)
    stats = dict(
        two_hit=float(np.mean(hits[inside] == 2)),
        gt2_hit=float(np.mean(hits[inside] > 2)),
        midplane_std=float(np.nanstd(mid[inside]) / T),
        asym=float(np.nanmean(np.abs((zmax - c) - (c - zmin))[inside]) / T),
    )
    maps = dict(hits=hits.reshape(N, N), thick=thick.reshape(N, N), mid=((mid - c) / T).reshape(N, N))
    return stats, maps


def screen(spec, out):
    m, nparts = load_clean(spec)
    name = os.path.splitext(os.path.basename(spec.replace("#", "_")))[0]
    info = dict(source=spec, watertight=bool(m.is_watertight), parts_before_cleaning=nparts,
                faces=len(m.faces), extents=[float(e) for e in m.extents], axes={})
    fig, ax = plt.subplots(3, 3, figsize=(10, 10))
    for axis in range(3):
        s, mp = screen_axis(m, axis)
        info["axes"][AXES[axis]] = {k: round(v, 3) for k, v in s.items()}
        ax[axis, 0].imshow(np.where(mp["hits"] > 0, mp["hits"], np.nan), origin="lower",
                           vmin=0, vmax=4, cmap="tab10")
        ax[axis, 0].set_title(f"view {AXES[axis]}: hits (brown = 2, ok)")
        ax[axis, 1].imshow(mp["thick"], origin="lower")
        ax[axis, 1].set_title("thickness")
        ax[axis, 2].imshow(mp["mid"], origin="lower", cmap="RdBu", vmin=-0.3, vmax=0.3)
        ax[axis, 2].set_title("mid-plane / max thickness")
        for a_ in ax[axis]:
            a_.set_xticks([])
            a_.set_yticks([])
    fig.suptitle(f"{name}  watertight={info['watertight']}  faces={info['faces']}")
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + ".png"), dpi=70)
    plt.close(fig)
    print(f"{name:26s} wt={info['watertight']!s:5} faces={info['faces']:6d} "
          + " | ".join(f"{k}: 2hit={v['two_hit']:.3f} mid={v['midplane_std']:.3f} asym={v['asym']:.3f}"
                       for k, v in info["axes"].items()))
    return name, info, m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meshes", nargs="+")
    ap.add_argument("--out", required=True, help="folder for panels and screen.json")
    ap.add_argument("--export", help="write the cleaned mesh to EXPORT/mesh.obj (one input only)")
    args = ap.parse_args()
    if args.export and len(args.meshes) != 1:
        ap.error("--export takes exactly one mesh")
    os.makedirs(args.out, exist_ok=True)
    jpath = os.path.join(args.out, "screen.json")
    report = json.load(open(jpath)) if os.path.exists(jpath) else {}
    for spec in args.meshes:
        name, info, m = screen(spec, args.out)
        report[name] = info
        if args.export:
            os.makedirs(args.export, exist_ok=True)
            m.export(os.path.join(args.export, "mesh.obj"), include_normals=False, include_texture=False)
            json.dump(info, open(os.path.join(args.export, "screen.json"), "w"), indent=1)
    json.dump(report, open(jpath, "w"), indent=1)


if __name__ == "__main__":
    main()
