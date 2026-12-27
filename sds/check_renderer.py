"""Acceptance test of the renderer's gradient (no Stable Diffusion).

Renders of a shape the handles can reach exactly stand in for the diffusion
model: the loss is the plain pixel difference to them. A sound renderer then
  1. gives the gradient that a finite difference gives (cosine near 1), also
     in the views where only the silhouette shows the thickness, and
  2. lets run_sds.py's optimizer recover the target's heights from them.
With hard silhouette edges (--edge-width 0) both fail: the gradient points
the wrong way from the end and from above, and the fit runs away to shapes
several times too fat.

  python sds/check_renderer.py --shape lime
  python sds/check_renderer.py --shape blub --edge-width 0        # the failure
  python sds/check_renderer.py --shape killer_whale \\
      --factors-csv sds/runs/killer_whale/sds_p2_p3.csv           # the oracle as target

Needs targets/<shape>/scene.json and its basis files (run_experiments.py or
scripts/probe_basis.py make them). Exits 1 when a check fails.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from handle_model import HandleModel, load_basis
from raster import orbit_camera, render
from run_sds import mesh_vertices, sample_view, top_camera
from scene import Scene

REPO = Path(__file__).resolve().parent.parent


def parse_args():
    ap = argparse.ArgumentParser(description="Acceptance test of the renderer's gradient.")
    ap.add_argument("--shape", required=True, help="folder under targets/")
    ap.add_argument("--method", default="P3")
    ap.add_argument("--set", dest="handle_set", default="fps_k8")
    ap.add_argument("--edge-width", type=float, default=1.0,
                    help="the renderer's soft edge half-width in pixels (0: hard edges)")
    ap.add_argument("--factors-csv", default=None,
                    help="target factors: the oracle row of this evaluate.py table "
                         "(default: random factors between 0.6 and 1.6)")
    ap.add_argument("--distance", type=float, default=3.2)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-gap", type=float, default=2.0,
                    help="pass: RMS height gap to the target after the fit, in px")
    ap.add_argument("--min-cos", type=float, default=0.5,
                    help="pass: cosine between the autograd and finite-difference gradients")
    return ap.parse_args()


def main():
    args = parse_args()
    dev = "cuda"
    target_dir = REPO / "targets" / args.shape
    scene = Scene(str(target_dir / "scene.json"))
    basis = load_basis(str(target_dir / "basis" / args.handle_set / f"basis_{args.method}.json"))
    model = HandleModel(scene, basis, device=dev)
    xy = torch.tensor(scene.V[:, :2], dtype=torch.float32, device=dev)
    Fc = torch.tensor(scene.F, dtype=torch.long, device=dev)
    interior = torch.tensor(scene.interior, device=dev)
    area = torch.tensor(scene.M, dtype=torch.float32, device=dev)
    free = ~basis.anchors

    if args.factors_csv:
        rows = list(csv.DictReader(open(args.factors_csv)))
        f_star = np.array(json.loads(next(
            r for r in rows if r["method"] == args.method and r["handles"] == args.handle_set
            and r["condition"] == "oracle")["factors"]))[free]
        what = "oracle factors"
    else:
        f_star = np.exp(np.random.default_rng(args.seed).uniform(np.log(0.6), np.log(1.6), int(free.sum())))
        what = "random factors"
    theta_star = torch.tensor(np.log(f_star), dtype=torch.float32, device=dev)
    zero = torch.zeros_like(theta_star)

    def shot(h, cam):
        return render(mesh_vertices(xy, h), Fc, cam[0], cam[1], args.res, args.res,
                      edge_width=args.edge_width)[0]

    def heights(theta):
        model.theta.data = theta.clone()
        return model.heights()

    with torch.no_grad():
        h_star = heights(theta_star).clone()
        h_start = heights(zero).clone()

    @torch.no_grad()
    def gap_px(h):
        d = (h - h_star)[interior] * scene.R
        return float(torch.sqrt((d * d).mean()))

    @torch.no_grad()
    def volume(h):
        return float((area * h.abs()).sum() / (area * h_star.abs()).sum())

    print(f"{args.shape} {args.method} {args.handle_set}, edge width {args.edge_width:g} px, "
          f"target: {what} {f_star.min():.2f}..{f_star.max():.2f}")
    print(f"  start: height gap {gap_px(h_start):.2f} px, volume {volume(h_start):.2f} of the target's")
    ok = True

    # 1. the gradient against a finite difference, view by view
    views = {"drawing view": orbit_camera(0, 0, args.distance),
             "three-quarter": orbit_camera(45, 15, args.distance),
             "from the end": orbit_camera(90, 0, args.distance),
             "from above": top_camera(args.distance)}
    eps = 0.05
    for name, cam in views.items():
        with torch.no_grad():
            target = shot(h_star, cam)

        def loss(theta, target=target, cam=cam):
            return ((shot(heights(theta), cam) - target) ** 2).sum()

        model.theta.grad = None
        loss(zero).backward()
        g_auto = model.theta.grad.detach().clone()
        g_fd = torch.zeros_like(zero)
        with torch.no_grad():
            for k in range(len(zero)):
                e = torch.zeros_like(zero)
                e[k] = eps
                g_fd[k] = (loss(zero + e) - loss(zero - e)) / (2 * eps)
        cos = float(torch.nn.functional.cosine_similarity(g_auto, g_fd, dim=0))
        good = cos >= args.min_cos
        ok &= good
        print(f"  gradient, {name:14} cos(autograd, finite difference) {cos:+.2f}  {'ok' if good else 'FAIL'}")

    # 2. fit the factors to the target's renders with the run's optimizer and views
    rng = random.Random(args.seed)
    theta = torch.nn.Parameter(zero.clone())
    model.theta = theta
    opt = torch.optim.Adam([theta], lr=0.01)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1 / args.steps))
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(args.steps):
        opt.zero_grad()
        total = 0.0
        for _ in range(3):
            az, el = sample_view(rng, 0.5)
            cam = orbit_camera(az, el, args.distance)
            with torch.no_grad():
                target = shot(h_star, cam)
            total = total + ((shot(model.heights(), cam) - target) ** 2).mean()
        (total / 3).backward()
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0) / (args.steps * 6)
    with torch.no_grad():
        h_end = model.heights().clone()
    f_end = torch.exp(theta.detach())
    gap = gap_px(h_end)
    good = gap <= args.max_gap
    ok &= good
    print(f"  image fit, {args.steps} steps: height gap {gap_px(h_start):.2f} -> {gap:.2f} px, "
          f"volume {volume(h_start):.2f} -> {volume(h_end):.2f}, factors "
          f"{float(f_end.min()):.2f}..{float(f_end.max()):.2f}  {'ok' if good else 'FAIL'}"
          f"  ({ms:.1f} ms per render)")
    print("  PASS" if ok else "  FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
