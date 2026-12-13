"""Optimize a Monster Mash scene with score distillation from Stable Diffusion.

Two parameterizations:
  --param pressure  the pressure change at every vertex (full or spectral)
  --param handles   only the factors of k handles, turned into heights by one
                    of the app's handle methods (handle_model.py)

  python run_sds.py --scene mm_sds_scene.json --prompt "a puffy cloud" --out runs/cloud
  python run_sds.py --scene mm_sds_scene.json --param handles --method P2 \
      --prompt "a puffy cloud" --out runs/cloud_p2

The handles are the scene's landmarks (placed in the app before Export for
SDS), or --handles-per-sheet k places k per sheet automatically.

Writes run.json (prompt, arguments, git commit), result.json (load it with
"Import SDS result" in the app), result.obj, progress images and log.csv into
--out; handle runs also write factors.json and basis/.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import time

import numpy as np
import torch
from PIL import Image

from handle_model import (METHODS, ROOT, HandleModel, compute_basis, load_basis,
                          place_handles, scene_with_handles)
from pressure import PressureModel
from raster import orbit_camera, render
from scene import Scene


def view_suffix(azimuth):
    a = (azimuth + 180) % 360 - 180
    if abs(a) <= 45:
        return "front view"
    if abs(a) >= 135:
        return "back view"
    return "side view"


def sample_view(rng, front_weight):
    elevation = rng.uniform(-10, 45)
    if rng.random() < front_weight:
        azimuth = rng.gauss(0, 50)
    else:
        azimuth = rng.uniform(-180, 180)
    return azimuth, elevation


def mesh_vertices(xy, h):
    return torch.cat([xy, h[:, None]], dim=1)


@torch.no_grad()
def save_views(path, xy, h, Fc, distance, res=256):
    tiles = []
    for azimuth in (0, 45, 90, 180):
        mvp, eye = orbit_camera(azimuth, 15, distance)
        img = render(mesh_vertices(xy, h), Fc, mvp, eye, res, res)
        tiles.append(img[0].cpu().numpy())
    grid = np.concatenate(tiles, axis=1)
    Image.fromarray((np.clip(grid, 0, 1) * 255).astype(np.uint8)).save(path)


def write_run_record(path, args):
    """Everything needed to reproduce the run: arguments, the scene's hash, the
    git commit (and whether the tree had changes)."""
    def git(*cmd):
        try:
            return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True,
                                  text=True).stdout.strip()
        except OSError:
            return ""
    with open(args.scene, "rb") as f:
        scene_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    record = {"args": vars(args), "scene_sha256": scene_hash,
              "git_commit": git("rev-parse", "HEAD"),
              "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(path, "w") as f:
        json.dump(record, f, indent=2)


def build_handle_model(args, scene, device):
    """The scene's landmarks, or automatically placed handles, and the chosen
    method's response matrix D from the C++ solver."""
    scene_path = args.scene
    basis_dir = os.path.join(args.out, "basis")
    os.makedirs(basis_dir, exist_ok=True)
    if args.handles_per_sheet > 0:
        vertices = place_handles(scene, args.handles_per_sheet, args.seed)
        scene_path = scene_with_handles(args.scene, vertices,
                                        os.path.join(basis_dir, "scene_with_handles.json"))
    elif not scene.landmarks:
        raise SystemExit("--param handles: the scene has no landmarks; place handles in "
                         "the app before exporting, or pass --handles-per-sheet k")
    paths = compute_basis(scene_path, (args.method,), args.radius, args.weight, basis_dir,
                          radius_px=args.radius_px)
    basis = load_basis(paths[args.method][0])
    return HandleModel(scene, basis, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--prompt", default="")
    ap.add_argument("--negative", default="")
    ap.add_argument("--param", choices=["pressure", "handles"], default="pressure")
    ap.add_argument("--rep", choices=["full", "spectral"], default="full",
                    help="pressure: every vertex, or the first --k eigenmodes")
    ap.add_argument("--k", type=int, default=20, help="spectral modes")
    ap.add_argument("--method", choices=METHODS, default="P2", help="handles: the method")
    ap.add_argument("--radius", type=float, default=4.0,
                    help="handles: G2/P2 falloff radius in mean edge lengths")
    ap.add_argument("--radius-px", type=float, default=None,
                    help="handles: G2/P2 falloff radius in canvas pixels (replaces --radius)")
    ap.add_argument("--weight", type=float, default=None,
                    help="handles: soft P3 weight (default: hard constraints)")
    ap.add_argument("--handles-per-sheet", type=int, default=0,
                    help="handles: place this many per sheet (0: the scene's landmarks)")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--reg", type=float, default=None,
                    help="regularizer weight: pressure 0.5 dp'M dp (default 1e-3), handles "
                         "0.5 mean (log f - log f_start)^2 (default 100)")
    ap.add_argument("--cfg", type=float, default=100.0)
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--distance", type=float, default=3.2)
    ap.add_argument("--front-weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--render-only", action="store_true",
                    help="only render the default inflation (no diffusion model)")
    args = ap.parse_args()
    if args.reg is None:
        # handles: the SDS gradient on a log-factor at the default inflation
        # averages ~2-10 (std ~30-150) for 8 handles on the ellipse, so 100
        # balances a typical handle near f = 2 (gradient 100 log 2 / 8)
        args.reg = 100.0 if args.param == "handles" else 1e-3

    os.makedirs(args.out, exist_ok=True)
    write_run_record(os.path.join(args.out, "run.json"), args)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda"

    scene = Scene(args.scene)
    if args.param == "handles":
        model = build_handle_model(args, scene, device)
        what = (f"handles: {args.method}, {len(model.basis.vertices)} handles "
                f"({int(model.basis.anchors.sum())} anchors)")
    else:
        model = PressureModel(scene, rep=args.rep, k=args.k, device=device)
        what = f"pressure: rep={args.rep}"
    model.project_landmarks()
    xy = torch.tensor(scene.V[:, :2], dtype=torch.float32, device=device)
    Fc = torch.tensor(scene.F, dtype=torch.long, device=device)
    print(f"{scene.n} vertices, {len(scene.F)} faces, {what}, params={model.theta.numel()}")

    save_views(os.path.join(args.out, "views_0000.png"), xy, model.heights().detach(),
               Fc, args.distance)
    if args.render_only:
        return

    from sds import StableDiffusionSDS
    guidance = StableDiffusionSDS(args.model, device)
    embeddings = {s: guidance.encode_text(f"{args.prompt}, {s}", args.negative)
                  for s in ("front view", "side view", "back view")}

    opt = torch.optim.Adam([model.theta], lr=args.lr)
    log = open(os.path.join(args.out, "log.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["iter", "t_max", "sds", "reg", "landmark_err", "f_min", "f_max", "ms"])
    has_factors = hasattr(model, "factors")

    for it in range(1, args.iters + 1):
        start = time.perf_counter()
        t_max = 0.98 - (0.98 - 0.5) * it / args.iters
        azimuth, elevation = sample_view(rng, args.front_weight)
        mvp, eye = orbit_camera(azimuth, elevation, args.distance)

        h = model.heights()
        img = render(mesh_vertices(xy, h), Fc, mvp, eye, args.res, args.res)
        sds = guidance.loss(img, embeddings[view_suffix(azimuth)], args.cfg, (0.02, t_max))
        reg = model.regularizer()
        loss = sds + args.reg * reg

        opt.zero_grad()
        loss.backward()
        opt.step()
        model.project_landmarks()

        ms = (time.perf_counter() - start) * 1000
        f_min = f_max = ""
        if has_factors:
            f = model.factors().detach()
            f_min, f_max = f"{f.min().item():.4f}", f"{f.max().item():.4f}"
        writer.writerow([it, f"{t_max:.3f}", f"{sds.item():.4f}", f"{reg.item():.6f}",
                         f"{model.landmark_error():.2e}", f_min, f_max, f"{ms:.1f}"])
        if it % 100 == 0 or it == args.iters:
            log.flush()
            save_views(os.path.join(args.out, f"views_{it:04d}.png"), xy,
                       model.heights().detach(), Fc, args.distance)
            print(f"iter {it}: sds {sds.item():.2f}, reg {reg.item():.4f}, {ms:.0f} ms/it")

    log.close()
    h = model.heights().detach().cpu().numpy()
    scene.write_result(os.path.join(args.out, "result.json"), h)
    scene.write_obj(os.path.join(args.out, "result.obj"), h)
    np.save(os.path.join(args.out, "theta.npy"), model.theta.detach().cpu().numpy())
    if has_factors:
        # the handles with their optimized factors: the same edit in the app
        # is these landmarks under the same method, radius and weight
        with open(os.path.join(args.out, "factors.json"), "w") as fh:
            json.dump({"method": args.method, "radius": model.basis.radius,
                       "radius_px": model.basis.radius_px, "weight": args.weight,
                       "landmarks": model.factor_table()}, fh, indent=1)
    print(f"wrote {args.out}/result.json")


if __name__ == "__main__":
    main()
