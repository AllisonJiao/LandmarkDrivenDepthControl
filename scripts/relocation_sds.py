"""Handle relocation under real SDS: the same start with handles fixed and
relocated (P3). The GT is used for the scores only.

The loop is run_sds.py's, with every setting from sds/configs (prompts, views,
timestep schedule, Adam with cosine decay, log-factor regularizer, factors
averaged at the end); A's files are not changed. Relocation is
sds/relocate.py with the settings frozen in relocation_prototype.py.

Both arms are the same until the first checkpoint, so that part is computed
once; from there each continues from the same state with the same random views,
timesteps and noise.

  python scripts/relocation_sds.py --shape lime --seeds 0 1 --out runs.jsonl
Finished (shape, start, seed) pairs in --out are skipped.

--controls RUNS.jsonl runs three controls for the relocated runs in that file:
  repeat      the fixed arm again: how far do identical runs differ?
  reset       handles fixed, but Adam restarted at every checkpoint, as a move does
  from_start  the relocated run's final positions, used from step 0 and kept
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

import relocation_prototype as R
from common import ROOT, read_json
from raster import orbit_camera, render
from run_sds import mesh_vertices, sample_view, view_name

STEP, MIN_GAIN, CHECKPOINTS, DECAY = 0.1, 0.01, (100, 160, 220), 0.96


class Arm:
    """All state of one optimization, so that it can be branched."""

    def __init__(self, p, S, seed, lr):
        self.S, self.it, self.lr = list(S), 0, lr
        self.theta = torch.zeros(2 * len(S), device=R.DEV, requires_grad=True)
        self.opt = torch.optim.Adam([self.theta], lr=lr)
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.torch_rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
        self.acc, self.moves, self.last, self.trace = np.zeros(p.scene.n), [], [], []
        self.bind(p)

    def bind(self, p):
        self.D, self.u0h = R.T(p.rel.response(self.S)), p.u0[p.rel.vertices(self.S)]

    def values(self):
        return self.theta.detach().cpu().numpy().astype(float)

    def branch(self, p):
        new = copy.copy(self)
        new.S, new.acc, new.rng = list(self.S), self.acc.copy(), copy.deepcopy(self.rng)
        new.moves, new.last, new.trace = list(self.moves), list(self.last), list(self.trace)
        new.theta = self.theta.detach().clone().requires_grad_()
        new.opt = torch.optim.Adam([new.theta], lr=self.lr)
        new.opt.load_state_dict(copy.deepcopy(self.opt.state_dict()))
        new.bind(p)
        return new


def advance(p, arm, until, relocate, sds_loss, cfg, args):
    torch.set_rng_state(arm.torch_rng[0])
    torch.cuda.set_rng_state(arm.torch_rng[1])
    n = args.iters
    while arm.it < until:
        arm.it += 1
        it = arm.it
        for g in arm.opt.param_groups:
            g["lr"] = cfg["lr"] * (cfg["lr_decay"] + (1 - cfg["lr_decay"]) * 0.5 * (1 + math.cos(math.pi * (it - 1) / n)))
        t_max = 0.98 - (0.98 - 0.5) * it / n
        arm.opt.zero_grad()
        a = 0.0
        for _ in range(cfg["views_per_step"]):
            du = arm.D @ ((torch.exp(2 * arm.theta) - 1) * arm.u0h)
            du.retain_grad()
            (sds_loss(du, *sample_view(arm.rng, cfg["front_weight"]), t_max) / cfg["views_per_step"]).backward()
            a = a + du.grad
        (cfg["reg"] * 0.5 * (arm.theta ** 2).mean()).backward()
        arm.opt.step()
        arm.acc = DECAY * arm.acc + (1 - DECAY) * a.cpu().numpy().astype(float)
        if relocate and it in args.checkpoints:
            th = arm.values()
            before = p.error_du(p.rel.du(arm.S, th))
            arm.S, th, moves = p.rel.relocate(arm.S, th, arm.acc, STEP, MIN_GAIN)
            arm.moves.append(dict(step=it, moves=moves, error_before=before, error_after=p.error_du(p.rel.du(arm.S, th))))
            if moves:
                with torch.no_grad():
                    arm.theta.copy_(R.T(th))
                arm.opt = torch.optim.Adam([arm.theta], lr=cfg["lr"])
                arm.acc = np.zeros(p.scene.n)
                arm.bind(p)
        if it > n - args.average_last:
            arm.last.append(arm.values())
        if it % 20 == 0:
            arm.trace.append([it, round(p.error_du(p.rel.du(arm.S, arm.values())), 3)])
    arm.torch_rng = (torch.get_rng_state(), torch.cuda.get_rng_state())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--start", default="fps_k4")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", required=True, help="JSON lines, appended")
    ap.add_argument("--iters", type=int, default=None, help="only for quick tests; default: the config's")
    ap.add_argument("--average-last", type=int, default=None)
    ap.add_argument("--controls", metavar="RUNS", help="run the controls for the relocated runs in this file")
    ap.add_argument("--checkpoints", type=int, nargs="+", default=list(CHECKPOINTS))
    args = ap.parse_args()
    cfg = read_json(ROOT / "sds" / "configs" / "default_handles.json")
    exp = read_json(ROOT / "sds" / "configs" / "experiments.json")
    args.iters, args.average_last = args.iters or cfg["iters"], args.average_last or cfg["average_last"]
    if max(args.checkpoints) > args.iters - args.average_last:
        raise SystemExit("a checkpoint falls into the averaged steps")
    done = set()
    if Path(args.out).exists():
        done = {(r["shape"], r["start"], r["seed"]) for r in map(json.loads, open(args.out, encoding="utf-8"))
                if r["mode"] == ("from_start" if args.controls else "relocate")}
    ref = {}
    if args.controls:
        ref = {(r["shape"], r["start"], r["seed"]): r["handles"] for r in map(json.loads, open(args.controls, encoding="utf-8"))
               if r["mode"] == "relocate"}
    seeds = [s for s in args.seeds if (args.shape, args.start, s) not in done]
    if not seeds:
        return

    from sds import StableDiffusionSDS
    p = R.Problem(args.shape, n_views=0)
    own = exp["shape_settings"].get(args.shape, {})
    sd = StableDiffusionSDS(cfg["model"], R.DEV)
    emb = {v: sd.encode_text(cfg["prompt_template"].format(prompt=exp["prompts"][args.shape], view=v), "")
           for v in ("front", "side", "back")}

    def sds_loss(du, azimuth, elevation, t_max):
        cam = orbit_camera(azimuth, elevation, cfg["distance"])
        im = render(mesh_vertices(p.xy, p.heights(du)), p.Fc, cam[0], cam[1], cfg["res"], cfg["res"],
                    edge_width=cfg["edge_width"])
        view = view_name(azimuth, own.get("drawing_view", "front"), own.get("facing", "right"))
        return sd.loss(im, emb[view], cfg["cfg"], (0.02, t_max))

    S0 = p.start(args.start)
    e0, o0 = p.error_du(np.zeros(p.scene.n)), p.oracle(S0)
    for seed in seeds:
        t0 = time.time()
        trunk = Arm(p, S0, seed, cfg["lr"])
        advance(p, trunk, args.checkpoints[0] - 1, False, sds_loss, cfg, args)
        recs = []
        for mode in ("repeat", "reset", "from_start") if args.controls else ("fixed", "relocate"):
            relocate = p.rel.relocate
            if mode == "from_start":
                every = {int(v): i for i, v in enumerate(p.rel.F)}
                S = [every[v] for v in ref[args.shape, args.start, seed][:len(S0)]]
                assert p.rel.vertices(S).tolist() == ref[args.shape, args.start, seed]
                arm = Arm(p, S, seed, cfg["lr"])
            else:
                arm = trunk.branch(p)
            if mode == "reset":  # reports a move, so advance() restarts Adam, but changes nothing
                p.rel.relocate = lambda S, th, *_: (list(S), th, 1)
            advance(p, arm, args.iters, mode in ("relocate", "reset"), sds_loss, cfg, args)
            p.rel.relocate = relocate
            th = np.mean(arm.last, 0)
            err = p.error_du(p.rel.du(arm.S, th))
            recs.append(dict(shape=args.shape, start=args.start, seed=seed, mode=mode, iters=args.iters, reg=cfg["reg"],
                             error=err, error_cpp=p.error_cpp(arm.S, th), error_default=e0, oracle_start=o0,
                             oracle_end=p.oracle(arm.S), gap_closed=(e0 - err) / (e0 - o0), relocations=arm.moves,
                             trace=arm.trace, handles=p.rel.vertices(arm.S).tolist(), factors=np.exp(th).tolist(),
                             step=STEP, min_gain=MIN_GAIN, checkpoints=args.checkpoints, decay=DECAY))
            print(f"{args.shape:12s} seed {seed} {mode:8s}: default {e0:5.2f} -> {err:5.2f} px (C++ {recs[-1]['error_cpp']:5.2f}), "
                  f"gap closed {recs[-1]['gap_closed']:+.2f} | oracle {o0:.2f} -> {recs[-1]['oracle_end']:.2f} | "
                  f"moves {[x['moves'] for x in arm.moves]} {time.time() - t0:.0f}s", flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))


if __name__ == "__main__":
    main()
