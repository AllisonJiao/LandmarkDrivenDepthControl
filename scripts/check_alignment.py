"""B3: check that a traced scene lines up with its GT template.

Compares the traced silhouette (the scene's triangles projected to the canvas)
with the GT silhouette (sds/targets/<shape>/hits.npy > 0), both in canvas pixels:
  - IoU, and the integer 2D shift (within +-search px) that maximizes it;
  - outline distance: for each outline vertex of the scene, the distance to
    the GT silhouette boundary in px (+ outside the GT, - inside);
  - coverage: fraction of interior scene vertices that land inside the GT
    silhouette (vertices outside have no GT depth).
Writes sds/targets/<shape>/alignment.json and alignment.png (overlay).

Usage: python scripts/check_alignment.py killer_whale [--scene PATH] [--search 15]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sds", "targets")


def raster_scene(V, F, W, H):
    """Mask of canvas pixels whose centre lies inside any scene triangle."""
    img = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(img)
    # PIL fills pixel (j, i) when its integer corner is inside; shift by
    # -0.5 so pixel centres are tested, matching sds/targets.py sampling
    P = V[:, :2] - 0.5
    for f in F:
        dr.polygon([tuple(P[k]) for k in f], fill=1)
    return np.asarray(img, bool)


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def shifted(m, dx, dy):
    out = np.zeros_like(m)
    H, W = m.shape
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[yd, xd] = m[ys, xs]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shape")
    ap.add_argument("--scene", help="default: sds/targets/<shape>/scene.json")
    ap.add_argument("--search", type=int, default=15, help="max shift searched, px")
    args = ap.parse_args()
    tdir = os.path.join(ROOT, args.shape)
    d = json.load(open(args.scene or os.path.join(tdir, "scene.json")))
    meta = json.load(open(os.path.join(tdir, "meta.json")))
    W, H = meta["image_size"]
    V, F = np.asarray(d["V"], float), np.asarray(d["F"], int)
    fixed = np.zeros(len(V), bool)
    fixed[np.asarray(d["fixed"], int)] = True

    gt = np.load(os.path.join(tdir, "hits.npy")) > 0
    tr = raster_scene(V, F, W, H)

    base = iou(tr, gt)
    best = (base, 0, 0)
    for dy in range(-args.search, args.search + 1):
        for dx in range(-args.search, args.search + 1):
            v = iou(shifted(tr, dx, dy), gt)
            if v > best[0]:
                best = (v, dx, dy)

    # signed distance to the GT boundary, px (+ outside GT)
    sd = ndimage.distance_transform_edt(~gt) - ndimage.distance_transform_edt(gt)
    def sample(xy):
        j = np.clip(np.floor(xy[:, 0]).astype(int), 0, W - 1)
        i = np.clip(np.floor(xy[:, 1]).astype(int), 0, H - 1)
        return sd[i, j], gt[i, j]
    od, _ = sample(V[fixed])
    _, inside = sample(V[~fixed])

    rep = dict(
        scene=os.path.abspath(args.scene) if args.scene else "scene.json",
        iou=round(base, 4), best_shift_px=[best[1], best[2]], iou_at_best_shift=round(best[0], 4),
        outline_dist_px=dict(mean_abs=round(float(np.abs(od).mean()), 2),
                             rms=round(float(np.sqrt((od ** 2).mean())), 2),
                             p95_abs=round(float(np.percentile(np.abs(od), 95)), 2),
                             max_abs=round(float(np.abs(od).max()), 2),
                             mean_signed=round(float(od.mean()), 2)),
        traced_px=int(tr.sum()), gt_px=int(gt.sum()),
        traced_outside_gt_px=int((tr & ~gt).sum()), gt_not_traced_px=int((gt & ~tr).sum()),
        interior_vertices_inside_gt=round(float(inside.mean()), 4),
    )
    json.dump(rep, open(os.path.join(tdir, "alignment.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rgb = np.ones((H, W, 3))
    rgb[gt & tr] = (0.75, 0.75, 0.75)
    rgb[gt & ~tr] = (0.2, 0.4, 0.9)   # GT not covered by the trace
    rgb[tr & ~gt] = (0.9, 0.3, 0.2)   # trace outside GT
    x0, y0, x1, y1 = meta["stats"]["bbox_px"]
    fig, ax = plt.subplots(figsize=(12, 12 * (y1 - y0 + 60) / (x1 - x0 + 60)))
    ax.imshow(rgb)
    ax.scatter(V[fixed, 0] - 0.5, V[fixed, 1] - 0.5, s=1, c="k")
    ax.set_xlim(x0 - 30, x1 + 30)
    ax.set_ylim(y1 + 30, y0 - 30)
    ax.set_title(f"{args.shape}: IoU {base:.3f} (best shift {best[1]},{best[2]} px -> {best[0]:.3f}); "
                 f"outline |d| mean {rep['outline_dist_px']['mean_abs']} px, max {rep['outline_dist_px']['max_abs']} px\n"
                 "grey = both, blue = GT not traced, red = traced outside GT, dots = scene outline")
    fig.tight_layout()
    fig.savefig(os.path.join(tdir, "alignment.png"), dpi=90)


if __name__ == "__main__":
    main()
