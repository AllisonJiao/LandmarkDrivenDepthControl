"""Prototype: handle relocation in the loop, with renders of the REAL shape as
the image signal (no Stable Diffusion).

The image loss is a stand-in for a good critic: it says whether relocation can
work, not whether it works under SDS. Everything else follows run_sds.py: its
cameras, 3 views per step, Adam with cosine decay, factors averaged over the
last 100 steps. --noise adds a random image gradient (8 px blobs) per view.

  fixed      the starting handles stay
  relocate   the same start; sds/relocate.py at --checkpoints

--reg adds a penalty with --weight:
  log-factor 0.5 mean (log f)^2, run_sds.py's regularizer
  energy     0.5 r' A r, the pressure energy of the shape change (relocate.py),
             scaled so that a uniform thickening costs the same as above
scripts/sds_signal.py measures which --noise and --weight match real SDS runs.

Both modes see the same views and noise for the same seed. The GT enters
through the renders and the final scores only.

  python scripts/relocation_prototype.py test --shape lime
  python scripts/relocation_prototype.py run  --shape lime --starts fps_k4 ee_k4 --out runs.jsonl
  python scripts/relocation_prototype.py plot        # results/relocation_prototype.{jsonl -> png}
"""
import argparse
import json
import random
import sys
import time

import numpy as np
import torch

from common import ROOT, TARGETS, solver_settings
from handles import Handle, HandleSet, mesh_fingerprint

sys.path.insert(0, str(ROOT / "sds"))
import evaluate as E  # noqa: E402
from raster import orbit_camera, render  # noqa: E402
from relocate import Relocator  # noqa: E402
from run_sds import mesh_vertices, sample_view  # noqa: E402

DEV, RES, DISTANCE = "cuda", 256, 3.2
STEPS, VIEWS, AVERAGE_LAST, LR, LR_DECAY = 400, 3, 100, 1e-2, 0.1


def T(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)


class Problem:
    def __init__(self, shape, n_views=60, method="P3"):
        self.shape, self.rel = shape, Relocator(shape, method)
        self.scene = s = self.rel.scene
        self.t = E.Target(shape)
        self.c = E.z_offset(self.t)[0]
        self.h_gt, self.valid = E.gt_heights(s, self.t, self.c)
        self.xy, self.Fc = T(s.V[:, :2]), torch.tensor(s.F, device=DEV)
        self.u0, self.sign = T(s.u0), torch.sign(T(s.u0))
        self.fixed = torch.tensor(s.is_fixed, device=DEV)
        g = E.gt_mesh(self.t, self.c)
        g.merge_vertices(merge_tex=True, merge_norm=True)
        V = g.vertices.copy()
        V[:, :2] = (V[:, :2] - s.center) / s.R
        V[:, 2] /= s.R
        gV, gF = T(V), torch.tensor(np.asarray(g.faces), device=DEV, dtype=torch.long)
        rng, self.pool = random.Random(0), []
        with torch.no_grad():  # hard edges, 3x supersampled: not our soft renderer
            for _ in range(n_views):
                cam = orbit_camera(*sample_view(rng, 0.5), DISTANCE)
                im = render(gV, gF, cam[0], cam[1], 3 * RES, 3 * RES, edge_width=0)[0]
                self.pool.append((cam, torch.nn.functional.avg_pool2d(im[None, None], 3)[0, 0]))

    def start(self, name):
        d = json.loads((TARGETS / self.shape / "handles" / f"{name}.json").read_text(encoding="utf-8"))
        return self.rel.sheet.local([h["vertex"] for h in d["handles"]])

    def heights(self, du):
        v = (self.sign * (self.u0 + du)).clamp(min=1e-6)
        return torch.where(self.fixed, torch.zeros_like(v), self.sign * torch.sqrt(v))

    def image_loss(self, du, view):
        cam, target = self.pool[view]
        im = render(mesh_vertices(self.xy, self.heights(du)), self.Fc, cam[0], cam[1], RES, RES)[0]
        return ((im - target) ** 2).sum(), im

    def error(self, h):
        return E.depth_error(self.scene, h, self.h_gt, self.valid, self.t.max_thickness)["mean_px"]

    def error_du(self, du):
        with torch.no_grad():
            return self.error(self.heights(T(du)).cpu().numpy().astype(float))

    def oracle(self, S):
        """Best error these positions allow."""
        D, v = self.rel.response(S), self.rel.vertices(S)
        r = E.oracle(D, self.scene.u0, E.to_u(np.where(self.valid, self.h_gt, 0)), self.scene.M, self.valid,
                     v, gn_steps=5, h_gt=self.h_gt)[0]
        return self.error_du(D @ r)

    def error_cpp(self, S, theta):
        """Error of the final handles solved by the app's C++ solver."""
        hs = HandleSet(handles=[Handle(vertex=int(v), depth=1.0) for v in self.rel.vertices(S)],
                       depth_unit="factor", mesh=mesh_fingerprint(self.scene))
        return self.error(E.solve_heights(str(TARGETS / self.shape / "scene.json"), hs, np.exp(theta), [self.rel.method],
                                          solver_settings())[self.rel.method])


def optimize(p, S, relocate, seed, noise, args):
    rel, rng = p.rel, random.Random(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    S = list(S)
    theta = torch.zeros(2 * len(S), device=DEV, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=LR)
    D, u0h = T(rel.response(S)), p.u0[rel.vertices(S)]
    A = T(rel.energy_matrix(S))
    acc, log, last = np.zeros(p.scene.n), [], []
    for it in range(1, STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = LR * (LR_DECAY + (1 - LR_DECAY) * 0.5 * (1 + np.cos(np.pi * (it - 1) / STEPS)))
        opt.zero_grad()
        du = D @ ((torch.exp(2 * theta) - 1) * u0h)
        du.retain_grad()  # dL/du at every vertex
        loss = 0.0
        for _ in range(VIEWS):
            l, im = p.image_loss(du, rng.randrange(len(p.pool)))
            if noise:
                z = torch.nn.functional.interpolate(torch.randn(1, 1, RES // 8, RES // 8, device=DEV, generator=gen),
                                                    size=RES, mode="bilinear")[0, 0]
                l = l + noise * (im * z).sum()
            loss = loss + l / VIEWS
        if args.reg == "log-factor":
            loss = loss + args.weight * 0.5 * (theta ** 2).mean()
        elif args.reg == "energy":  # through r, not du: du.grad stays the image's
            r = (torch.exp(2 * theta) - 1) * u0h
            loss = loss + args.weight * 0.5 * (r @ A @ r)
        loss.backward()
        opt.step()
        if relocate:
            acc = args.decay * acc + (1 - args.decay) * du.grad.cpu().numpy().astype(float)
            if it in args.checkpoints:
                th = theta.detach().cpu().numpy().astype(float)
                before = rel.du(S, th)
                S, th, moves = rel.relocate(S, th, acc, args.step, args.min_gain, args.refit_to)
                log.append(dict(step=it, moves=moves, error_before=p.error_du(before),
                                error_after=p.error_du(rel.du(S, th))))
                if moves:  # Adam's history belongs to the old handles
                    with torch.no_grad():
                        theta.copy_(T(th))
                    opt = torch.optim.Adam([theta], lr=LR)
                    D, u0h, acc = T(rel.response(S)), p.u0[rel.vertices(S)], np.zeros(p.scene.n)
                    A = T(rel.energy_matrix(S))
        if it > STEPS - AVERAGE_LAST:
            last.append(theta.detach().cpu().numpy().astype(float))
    return S, np.mean(last, 0), log


def cmd_run(args):
    if max(args.checkpoints) > STEPS - AVERAGE_LAST:
        raise SystemExit("a checkpoint falls into the averaged steps")
    p = Problem(args.shape)
    for start in args.starts:
        S0 = p.start(start)
        for seed in args.seeds:
            for mode in args.modes:
                t0 = time.time()
                S, th, log = optimize(p, S0, mode == "relocate", seed, args.noise, args)
                rec = dict(shape=args.shape, start=start, mode=mode, seed=seed, noise=args.noise, reg=args.reg, weight=args.weight, step=args.step,
                           min_gain=args.min_gain, refit_to=args.refit_to, checkpoints=args.checkpoints, error=p.error_du(p.rel.du(S, th)),
                           error_cpp=p.error_cpp(S, th), oracle_start=p.oracle(S0), oracle_end=p.oracle(S),
                           relocations=log, handles=p.rel.vertices(S).tolist(), factors=np.exp(th).tolist(),
                           seconds=round(time.time() - t0, 1))
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{args.shape:12s} {start:7s} noise {args.noise:g} seed {seed} {mode:8s} "
                      f"{args.reg} {args.weight:g}: {rec['error']:5.2f} px (C++ {rec['error_cpp']:5.2f}) | oracle "
                      f"{rec['oracle_start']:5.2f} -> {rec['oracle_end']:5.2f} | moves "
                      f"{[x['moves'] for x in log]} {rec['seconds']:.0f}s", flush=True)


def cmd_test(args):
    p = Problem(args.shape, n_views=12)
    rel, s, ok = p.rel, p.scene, True

    def check(name, good, detail):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {name}: {detail}")

    S = p.start("fps_k8")
    D, v = E.get_basis(args.shape, "handles/fps_k8", ["P3"])["P3"]
    d = np.abs(D - rel.response(S)).max()
    check("response vs C++", np.array_equal(v, rel.vertices(S)) and d < 1e-8, f"max difference {d:.1e}")

    th = np.random.default_rng(0).uniform(-0.3, 0.3, 2 * len(S))
    d = np.abs(rel.refit(S, rel.split(rel.du(S, th))) - th).max()
    check("refit keeps an unmoved shape", d < 1e-8, f"log-factors differ by {d:.1e}")

    # the energy is the shape's: P3's own dp' M dp, and the same after adding
    # handles that sit exactly on the surface (the log-factor penalty is not)
    du, F, L, M = rel.du(S, th), rel.F, s.L[rel.F][:, rel.F], s.M[rel.F]
    target = lambda S, t: (np.exp(2 * t) - 1) * s.u0[rel.vertices(S)]  # noqa: E731
    e = lambda S, t: float(target(S, t) @ rel.energy_matrix(S) @ target(S, t))  # noqa: E731
    p0 = np.median((L @ s.u0[F]) / M)
    direct = sum(float(((L @ y) ** 2 / M).sum()) for y in rel.split(du).T) / (8 * p0 ** 2 * M.sum())
    more = S + [v for v in p.start("ee_k8") if v not in S]
    th2 = rel.refit(more, rel.split(du))
    check("energy penalty", abs(e(S, th) / direct - 1) < 1e-6 and abs(e(more, th2) / direct - 1) < 1e-6,
          f"{e(S, th):.5f}, from the pressure {direct:.5f}, same shape with {len(more)} handles {e(more, th2):.5f} "
          f"(log-factor penalty {np.mean(th ** 2):.5f} -> {np.mean(th2 ** 2):.5f})")
    t11 = np.full(2 * len(S), np.log(1.1))
    print(f"  info every factor 1.1: energy {e(S, t11):.5f}, log-factor {np.log(1.1) ** 2:.5f}")

    # a target made by other handles: the search must be able to reach it better
    hidden = p.start("ee_k4")
    target = rel.split(rel.du(hidden, np.random.default_rng(1).uniform(-0.3, 0.3, 8)))
    miss = lambda S: float(((rel.sw[:, None] * (target - rel.split(rel.du(S, rel.refit(S, target))))) ** 2).sum())  # noqa: E731
    a = p.start("fps_k4")
    b, moves = rel.search(a, target, 0.0)
    check("hidden handles", miss(b) < 0.1 * miss(a), f"error left {miss(b) / miss(a):.3f} of the start's, {moves} moves, "
          f"{len(set(b) & set(hidden))}/4 positions recovered")

    # the step must lower the image loss (sign conventions, both sheets)
    du = torch.zeros(s.n, device=DEV, requires_grad=True)
    total = lambda x: sum(p.image_loss(x, i)[0] for i in range(12))  # noqa: E731
    l0 = total(du)
    l0.backward()
    a = du.grad.cpu().numpy().astype(float)
    y = rel.step(a, 0.02)
    full = np.zeros(s.n)
    full[rel.F], full[rel.B] = y[:, 0], y[:, 1]
    with torch.no_grad():
        l1, l2 = float(total(T(full))), float(total(T(-full)))
    check("step lowers the image loss", l1 < float(l0) < l2, f"{float(l0):.0f} -> {l1:.0f} (opposite step {l2:.0f})")

    # ceiling: the search given the real heights
    tgt = rel.split(np.where(p.valid, E.to_u(np.where(p.valid, p.h_gt, 0)) - s.u0, 0.0))
    for name in ("fps_k4", "ee_k4", "fps_k8", "ee_k8"):
        S = p.start(name)
        b, moves = rel.search(S, tgt, 0.0)
        print(f"  info {name}: oracle {p.oracle(S):.2f} px, positions chosen for the real shape {p.oracle(b):.2f} px")
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


def cmd_plot(args):
    """Fixed -> relocated error per shape and start, mean over seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = ROOT / "results" / "relocation_prototype.jsonl"
    runs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    shapes = ["killer_whale", "avocado", "lime", "blub", "kiwi"]
    starts = [("fps_k4", "FPS, 4"), ("ee_k4", "expected error, 4"), ("fps_k8", "FPS, 8"), ("ee_k8", "expected error, 8")]
    fig, axes = plt.subplots(2, len(shapes), figsize=(15, 5), sharex=True, sharey=True)
    for row, noise in zip(axes, (0, 1)):
        for ax, s in zip(row, shapes):
            for y, (st, _) in enumerate(starts):
                a, b = (np.mean([r["error"] for r in runs if (r["shape"], r["start"], r["noise"], r["mode"])
                                 == (s, st, noise, m)]) for m in ("fixed", "relocate"))
                ax.plot([a, b], [y, y], color="0.75", lw=2, zorder=1)
                ax.scatter(a, y, color="#2a78d6", s=36, zorder=2, label="handles fixed" if y == 0 else None)
                ax.scatter(b, y, color="#eb6834", marker="D", s=32, zorder=3, label="relocated" if y == 0 else None)
            ax.set_yticks(range(len(starts)), [n for _, n in starts])
            ax.set_title(f"{s.replace('_', ' ')}, {'noisy' if noise else 'clean'}", fontsize=10)
            ax.grid(axis="x", color="0.92")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlim(left=0)
    for ax in axes[1]:
        ax.set_xlabel("depth error (px)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path.with_suffix(".png"), dpi=120)
    print(f"-> {path.with_suffix('.png')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test")
    t.add_argument("--shape", required=True)
    r = sub.add_parser("run")
    r.add_argument("--shape", required=True)
    r.add_argument("--starts", nargs="+", default=["fps_k4", "ee_k4", "fps_k8", "ee_k8"])
    r.add_argument("--modes", nargs="+", default=["fixed", "relocate"], choices=["fixed", "relocate"])
    r.add_argument("--seeds", type=int, nargs="+", default=[0])
    r.add_argument("--noise", type=float, default=0.0)
    r.add_argument("--reg", choices=["none", "log-factor", "energy"], default="none")
    r.add_argument("--weight", type=float, default=0.0, help="of --reg")
    r.add_argument("--step", type=float, default=0.1, help="target RMS height change, fraction of the default's")
    r.add_argument("--min-gain", type=float, default=0.01, help="least gain of a move, fraction of the step")
    r.add_argument("--refit-to", choices=["current", "target"], default="current", help="what new factors reproduce")
    r.add_argument("--checkpoints", type=int, nargs="+", default=[100, 160, 220])
    r.add_argument("--decay", type=float, default=0.96, help="running average of the vertex gradient")
    r.add_argument("--out", required=True, help="JSON lines, appended")
    sub.add_parser("plot")
    args = ap.parse_args()
    {"test": cmd_test, "run": cmd_run, "plot": cmd_plot}[args.cmd](args)


if __name__ == "__main__":
    main()
