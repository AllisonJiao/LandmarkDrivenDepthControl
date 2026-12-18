"""B2: ground-truth targets for a shape: the template to trace in the app and
the front/back depth maps to evaluate against.

Input:  sds/targets/<shape>/mesh.obj   (from scripts/screen_shapes.py)
Output: sds/targets/<shape>/
  template.png      1000 x 800 grey render (white background, dark outline);
                    import it in the app with "Import template image..." --
                    at exactly the canvas size the app neither scales nor
                    shifts it, so template pixel = canvas pixel
  depth_front.npy   (800, 1000) float32, z of the hit nearest the viewer, px
  depth_back.npy    (800, 1000) float32, z of the farthest hit, px
                    (NaN where the ray misses)
  hits.npy          (800, 1000) uint8, number of ray hits per pixel
                    (2 = two-sided height field; >2 = overlapping parts)
  meta.json         the mapping mesh -> canvas (see below) and statistics
  overview.png      template, depth maps, thickness and hit map

Frames.  The camera looks along -z of the *camera frame* (right, up, toward):
  p_cam = R @ (p_mesh - center)          R rows = right, up, toward (unit axes)
  x_canvas = W/2 + s * p_cam[0]          column, pixels
  y_canvas = H/2 - s * p_cam[1]          row, pixels (y down, like the app)
  z_px     = s * p_cam[2]                height, pixels (> 0 towards viewer)
Pixel (row i, col j) is sampled at its centre (j + 0.5, i + 0.5).  The depth
maps are relative to the mesh's bounding-box centre; the offset c that puts
the outline at z = 0 is estimated later from these maps (B5), not here.
Thickness uses the same s as x and y; never rescale it separately.

Usage:
  python sds/targets.py avocado                 # preset orientation
  python sds/targets.py all
  python sds/targets.py whale --mesh path.obj --right +z --up +y --span 500
"""
import argparse
import json
import os
import sys

import numpy as np
import trimesh
from PIL import Image

W, H = 1000, 800  # app canvas (src/main.cpp)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "targets")  # sds/targets

# right / up axes in the mesh's own frame; toward-viewer = right x up
PRESETS = {
    "avocado": dict(right="+x", up="+y"),
    "kiwi": dict(right="+x", up="+y"),
    "lime": dict(right="+x", up="+y"),
    "killer_whale": dict(right="+z", up="+y", span=800.0),  # slender: enlarge
    "blub": dict(right="+z", up="+y"),
}


def axis_vec(spec):
    sign = -1.0 if spec[0] == "-" else 1.0
    v = np.zeros(3)
    v["xyz".index(spec[-1])] = sign
    return v


def camera_rotation(right, up):
    r, u = axis_vec(right), axis_vec(up)
    if abs(r @ u) > 0:
        raise ValueError(f"right {right} and up {up} must be different axes")
    return np.stack([r, u, np.cross(r, u)])


def cast(mesh_px, rows, cols, chunk=200_000):
    """Rays along -z through pixel centres; returns hit count, z max/min and
    the face hit nearest the viewer, per pixel (flat over rows x cols)."""
    x = cols + 0.5 - W / 2
    y = H / 2 - (rows + 0.5)
    z0 = mesh_px.bounds[1, 2] + 10.0
    n = len(rows)
    hits = np.zeros(n, np.int32)
    zf = np.full(n, np.nan)
    zb = np.full(n, np.nan)
    tri = np.full(n, -1, np.int64)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        org = np.stack([x[a:b], y[a:b], np.full(b - a, z0)], 1)
        d = np.tile([0.0, 0.0, -1.0], (b - a, 1))
        loc, ri, ti = mesh_px.ray.intersects_location(org, d, multiple_hits=True)
        ri = ri + a
        hits[a:b] += np.bincount(ri - a, minlength=b - a).astype(np.int32)
        z = loc[:, 2]
        np.fmax.at(zf, ri, z)
        np.fmin.at(zb, ri, z)
        # face of the front hit: the hit with z == zf
        front = np.isclose(z, zf[ri])
        tri[ri[front]] = ti[front]
    return hits, zf, zb, tri


def build(shape, mesh_path=None, right=None, up=None, span=None, out=None):
    out = out or os.path.join(ROOT, shape)
    mesh_path = mesh_path or os.path.join(out, "mesh.obj")
    preset = PRESETS.get(shape, {})
    right = right or preset.get("right", "+x")
    up = up or preset.get("up", "+y")
    span = span or preset.get("span", 500.0)

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    R = camera_rotation(right, up)
    lo, hi = mesh.bounds
    center = 0.5 * (lo + hi)
    p_cam = (mesh.vertices - center) @ R.T
    ext = p_cam.max(0) - p_cam.min(0)
    # object spans `span` px along its longer image axis, with a 5% margin
    s = min(span / max(ext[0], ext[1]), 0.95 * W / ext[0], 0.95 * H / ext[1])
    mesh_px = trimesh.Trimesh(s * p_cam, mesh.faces, process=False)

    # only cast inside the projected bounding box (+2 px)
    c0 = int(max(0, np.floor(W / 2 + mesh_px.bounds[0, 0]) - 2))
    c1 = int(min(W, np.ceil(W / 2 + mesh_px.bounds[1, 0]) + 2))
    r0 = int(max(0, np.floor(H / 2 - mesh_px.bounds[1, 1]) - 2))
    r1 = int(min(H, np.ceil(H / 2 - mesh_px.bounds[0, 1]) + 2))
    rr, cc = np.mgrid[r0:r1, c0:c1]
    hits_f, zf_f, zb_f, tri_f = cast(mesh_px, rr.ravel().astype(float), cc.ravel().astype(float))

    hits = np.zeros((H, W), np.uint8)
    zf = np.full((H, W), np.nan, np.float32)
    zb = np.full((H, W), np.nan, np.float32)
    tri = np.full((H, W), -1, np.int64)
    sl = (slice(r0, r1), slice(c0, c1))
    hits[sl] = np.minimum(hits_f, 255).reshape(rr.shape)
    zf[sl] = zf_f.reshape(rr.shape)
    zb[sl] = zb_f.reshape(rr.shape)
    tri[sl] = tri_f.reshape(rr.shape)
    mask = hits > 0

    # template: Lambert shading of the front surface, light from the viewer
    shade = np.ones((H, W))
    n = mesh_px.face_normals[tri[mask]]
    shade[mask] = 0.30 + 0.65 * np.clip(n[:, 2], 0, 1)
    edge = mask & ~_erode(mask)
    shade[edge] = 0.0
    img = (np.clip(shade, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img, "L").convert("RGB").save(os.path.join(out, "template.png"))

    np.save(os.path.join(out, "depth_front.npy"), zf)
    np.save(os.path.join(out, "depth_back.npy"), zb)
    np.save(os.path.join(out, "hits.npy"), hits)

    thick = zf - zb
    hm = hits[mask]
    stats = dict(
        silhouette_px=int(mask.sum()),
        two_hit=float(np.mean(hm == 2)),
        more_than_two=float(np.mean(hm > 2)),
        odd=float(np.mean(hm % 2 == 1)),
        max_thickness_px=float(np.nanmax(thick)),
        bbox_px=[float(v) for v in (W / 2 + mesh_px.bounds[0, 0], H / 2 - mesh_px.bounds[1, 1],
                                     W / 2 + mesh_px.bounds[1, 0], H / 2 - mesh_px.bounds[0, 1])],
    )
    meta = dict(
        version=1, shape=shape, span_px=float(span), mesh=os.path.relpath(mesh_path, out).replace("\\", "/"),
        image_size=[W, H], right=right, up=up,
        R=R.tolist(), center=center.tolist(), scale_px_per_unit=float(s),
        canvas_center=[W / 2, H / 2],
        mapping="p_cam = R @ (p - center); x = W/2 + s*p_cam[0]; y = H/2 - s*p_cam[1]; z_px = s*p_cam[2]",
        pixel_sampling="pixel (row i, col j) sampled at canvas (j + 0.5, i + 0.5)",
        depth_front="max z_px over hits (nearest the viewer); NaN outside the silhouette",
        depth_back="min z_px over hits; NaN outside the silhouette",
        stats=stats,
    )
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    _overview(out, shape, img, zf, zb, hits, meta)
    print(f"{shape:14s} s={s:9.3f} px/unit  silhouette={stats['silhouette_px']:6d} px  "
          f"two-hit={stats['two_hit']:.3f}  >2={stats['more_than_two']:.3f}  odd={stats['odd']:.4f}  "
          f"max thickness={stats['max_thickness_px']:.1f} px")
    return meta


def _erode(m):
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return e


def _overview(out, shape, img, zf, zb, hits, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, y0, x1, y1 = meta["stats"]["bbox_px"]
    pad = 20
    crop = (slice(max(0, int(y0) - pad), min(H, int(y1) + pad)),
            slice(max(0, int(x0) - pad), min(W, int(x1) + pad)))
    ext = [crop[1].start, crop[1].stop, crop[0].stop, crop[0].start]
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    ax[0].imshow(img[crop], cmap="gray", vmin=0, vmax=255, extent=ext)
    ax[0].set_title("template.png (crop)")
    v = np.nanmax(np.abs(np.concatenate([zf[~np.isnan(zf)], zb[~np.isnan(zb)]])))
    for a, d, t in ((ax[1], zf, "depth_front (px)"), (ax[2], zb, "depth_back (px)")):
        im = a.imshow(d[crop], cmap="RdBu_r", vmin=-v, vmax=v, extent=ext)
        a.set_title(t)
        fig.colorbar(im, ax=a, fraction=0.046)
    im = ax[3].imshow((zf - zb)[crop], extent=ext)
    ax[3].set_title("thickness (px)")
    fig.colorbar(im, ax=ax[3], fraction=0.046)
    hm = np.where(hits > 0, hits, np.nan).astype(float)
    im = ax[4].imshow(hm[crop], cmap="viridis", vmin=1, vmax=4, extent=ext)
    st = meta["stats"]
    ax[4].set_title(f"hits (two-hit {st['two_hit']:.3f}, >2 {st['more_than_two']:.3f})")
    fig.colorbar(im, ax=ax[4], fraction=0.046)
    fig.suptitle(f"{shape}: right={meta['right']} up={meta['up']}  s={meta['scale_px_per_unit']:.3f} px/unit  "
                 "(axes in canvas pixels)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "overview.png"), dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shape", help="folder name under targets/, or 'all' for every preset")
    ap.add_argument("--mesh", help="default: sds/targets/<shape>/mesh.obj")
    ap.add_argument("--right", help="mesh axis pointing right in the image, e.g. +x, -z")
    ap.add_argument("--up", help="mesh axis pointing up in the image, e.g. +y")
    ap.add_argument("--span", type=float, help="object size along its longer image axis, px (default: preset or 500)")
    args = ap.parse_args()
    shapes = sorted(PRESETS) if args.shape == "all" else [args.shape]
    for sh in shapes:
        if not os.path.isdir(os.path.join(ROOT, sh)) and not args.mesh:
            print(f"skip {sh}: no targets/{sh}/", file=sys.stderr)
            continue
        build(sh, args.mesh, args.right, args.up, args.span)


if __name__ == "__main__":
    main()
