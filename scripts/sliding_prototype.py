"""Prototype: the full loop with continuous handle positions (sds/sliding.py),
with renders of the REAL shape as the reference.

Same images, cameras, step count and factor updates as relocation_prototype.py,
so its fixed and relocate (jump-only) runs are the baselines. Handles are at mesh
vertices in every render and error. GT heights are used for the scores only.

  start  refdriven REFERENCE-DRIVEN PLACEMENT: --map-steps rounds of "render,
                   compare, bend every vertex a little", then greedy + swaps for
                   the k vertices that best reproduce the change found
         fps, ee   existing sets (sketch only)
         gtopt     handles/ref_<method>_k*: GT-optimized placement, a yardstick that
                   uses the real heights
  mode   fixed | slide | full (slide + jumps)

  python scripts/sliding_prototype.py test --shape lime
  python scripts/sliding_prototype.py run --shape lime --k 4 --starts refdriven --modes fixed full --out runs.jsonl
  python scripts/sliding_prototype.py plot   # results/sliding_prototype.png
  python scripts/sliding_prototype.py place --shape lime   # handles/refdriven_P3_k*.json (seed 0)
  python scripts/sliding_prototype.py summary   [--method P2]   # figure and tables of refdriven_test*.jsonl

With mode fixed, every start is a select-once strategy: positions are chosen
before the loop and only the factors are optimized.

--method P1 | P2 | P3: how handles deform the shape, in the optimization and in
reference-driven selection. The wanted change itself is found the same way for
all three (free, smoothed pressure). Sliding and jumps exist for P3 only.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import relocation_prototype as R
from common import TARGETS, read_json
from expected_error_placement import write_set
from greedy_placement import mirror_map
from sliding import Slider

FREEZE = R.STEPS - R.AVERAGE_LAST  # positions are final when factor averaging starts


def vertex_gradient(p, du, views):
    x = R.T(du).requires_grad_()
    for v in views:
        (p.image_loss(x, v)[0] / len(views)).backward()
    return x.grad.cpu().numpy().astype(float)


def wanted_change(p, steps, seed, fraction=0.1, views=12):
    """The change of the default shape the reference asks for, every vertex free
    but smoothed by P3's kernel. steps = 1: a single map from all views."""
    if steps == 1:
        return p.rel.step(vertex_gradient(p, np.zeros(p.scene.n), range(len(p.pool))), fraction)
    rng, du = random.Random(seed + 1000), np.zeros((len(p.rel.F), 2))
    for i in range(steps):
        a = vertex_gradient(p, full(p, du), [rng.randrange(len(p.pool)) for _ in range(views)])
        du = du + p.rel.step(a, fraction * (1 - i / steps))
    return du


def full(p, two):
    x = np.zeros(p.scene.n)
    x[p.rel.F], x[p.rel.B] = two[:, 0], two[:, 1]
    return x


def optimize(p, sl, S, mode, seed, args):
    rel, rng, S, k = p.rel, random.Random(seed), list(S), len(S)
    theta = torch.zeros(2 * k, device=R.DEV, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=R.LR)
    bind = lambda S: (R.T(rel.response(S)), p.u0[rel.vertices(S)])  # noqa: E731
    val = lambda: theta.detach().cpu().numpy().astype(float)        # noqa: E731
    D, u0h = bind(S)
    c, m1, m2, age = sl.XY[S].copy(), np.zeros((k, 2)), np.zeros(k), np.zeros(k)
    acc, last, log, path, trace = np.zeros(p.scene.n), [], [], np.zeros(k), []
    snaps = 0
    for it in range(1, R.STEPS + 1):
        decay = R.LR_DECAY + (1 - R.LR_DECAY) * 0.5 * (1 + np.cos(np.pi * (it - 1) / R.STEPS))
        for g in opt.param_groups:
            g["lr"] = R.LR * decay
        opt.zero_grad()
        du = D @ ((torch.exp(2 * theta) - 1) * u0h)
        du.retain_grad()
        sum(p.image_loss(du, rng.randrange(len(p.pool)))[0] / R.VIEWS for _ in range(R.VIEWS)).backward()
        a = du.grad.cpu().numpy().astype(float)
        th_used = val()
        opt.step()
        if mode != "fixed" and it <= FREEZE:
            acc = args.decay * acc + (1 - args.decay) * a
            th, new = val(), S
            if it > args.warmup:
                g = sl.position_gradient(S, th_used, a, c)
                age += 1
                m1 = 0.9 * m1 + 0.1 * g
                m2 = 0.99 * m2 + 0.01 * (g ** 2).sum(1)
                move = (m1 / (1 - 0.9 ** age)[:, None]) / (np.sqrt(m2 / (1 - 0.99 ** age)) + 1e-30)[:, None]
                before, c = c, sl.inside(c - args.speed * sl.edge * decay * move)
                path += np.linalg.norm(c - before, axis=1)
                new = sl.snap(c, S, sl.strengths(S, th))
                snaps += sum(x != y for x, y in zip(S, new))
                if new != S:
                    th = sl.carry(S, th, new, args.keep)
            if mode == "full" and it >= args.jump_from and it % args.jump_every == 0:
                j = sl.jump(new, th, acc, args.step, args.min_gain)
                if j:
                    i, v = j
                    after = new[:i] + [v] + new[i + 1:]
                    th2 = sl.carry(new, th, after, "shape")
                    log.append(dict(step=it, handle=i, px=round(float(np.linalg.norm(sl.XY[v] - sl.XY[new[i]])), 1),
                                    error_before=p.error_du(rel.du(new, th)), error_after=p.error_du(rel.du(after, th2))))
                    new, th = after, th2
                    c[i], m1[i], m2[i], age[i] = sl.XY[v], 0, 0, 0
                    st = opt.state[theta]
                    for q in ("exp_avg", "exp_avg_sq"):
                        st[q][[i, i + k]] = 0
            if new != S:
                S = new
                with torch.no_grad():
                    theta.copy_(R.T(th))
                D, u0h = bind(S)
        if it > FREEZE:
            last.append(val())
        if it % 50 == 0:
            trace.append([it, round(p.error_du(rel.du(S, val())), 2)])
    return S, np.mean(last, 0), dict(jumps=log, snaps=snaps, path_px=path.round(1).tolist(), trace=trace)


def slider(p):
    return Slider(p.rel, float(read_json(TARGETS / p.shape / "scene.json")["mean_edge"]))


def cmd_run(args):
    if args.method != "P3" and args.modes != ["fixed"]:
        raise SystemExit("sliding and jumps are built for P3 only: use --modes fixed")
    p = R.Problem(args.shape, method=args.method)
    sl, done = slider(p), set()
    if args.resume and Path(args.out).exists():
        done = {(r.get("method", "P3"), r["shape"], r["k"], r["start"], r["mode"], r["seed"]) for r in map(json.loads, open(args.out, encoding="utf-8"))}
    for seed in args.seeds:
        want = wanted_change(p, args.map_steps, seed) if "refdriven" in args.starts else None
        for k in args.k:
            for start in args.starts:
                S0 = sl.select(want, k) if start == "refdriven" else p.start(f"{'ref_' + args.method if start == 'gtopt' else start}_k{k}")
                for mode in args.modes:
                    if (args.method, args.shape, k, start, mode, seed) in done:
                        continue
                    t0 = time.time()
                    S, th, info = optimize(p, sl, S0, mode, seed, args)
                    rec = dict(method=args.method, shape=args.shape, k=k, start=start, mode=mode, seed=seed, speed=args.speed, keep=args.keep,
                               map_steps=args.map_steps, warmup=args.warmup, jump_from=args.jump_from, jump_every=args.jump_every,
                               step=args.step, min_gain=args.min_gain, error=p.error_du(p.rel.du(S, th)),
                               error_cpp=p.error_cpp(S, th), oracle_start=p.oracle(S0), oracle_end=p.oracle(S), **info,
                               map_error=p.error_du(full(p, want)) if start == "refdriven" else None,
                               start_handles=p.rel.vertices(S0).tolist(), handles=p.rel.vertices(S).tolist(),
                               factors=np.exp(th).tolist(), seconds=round(time.time() - t0, 1))
                    with open(args.out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"{args.method} {args.shape:12s} k{k} {start:9s} {mode:5s} seed {seed} speed {args.speed:g} {args.keep} map {args.map_steps}: "
                          f"{rec['error']:5.2f} px (C++ {rec['error_cpp']:5.2f}) | oracle {rec['oracle_start']:5.2f} -> "
                          f"{rec['oracle_end']:5.2f} | snaps {info['snaps']} jumps {len(info['jumps'])} {rec['seconds']:.0f}s", flush=True)


def cmd_place(args):
    p = R.Problem(args.shape, method=args.method)
    sl, want = slider(p), wanted_change(p, args.map_steps, args.seed)
    for k in args.k:
        S = sl.select(want, k)
        write_set(p.rel.sheet, mirror_map(p.scene), S, TARGETS / args.shape / "handles" / f"refdriven_{args.method}_k{k}.json")
        print(f"{args.method} {args.shape} k{k}: oracle {p.oracle(S):.2f} px")


def cmd_test(args):
    p, ok = R.Problem(args.shape, n_views=12), True
    sl, rel = slider(p), p.rel
    rng = np.random.default_rng(0)

    def check(name, good, detail):
        nonlocal ok
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {name}: {detail}")

    lin = sl.XY @ np.array([[2.0, 0.5], [-1.0, 3.0]])
    deep = np.array([i for i in rel.cand if np.linalg.norm(sl.P[rel.scene.is_fixed] - sl.XY[i], axis=1).min() > 4 * sl.edge])
    c = sl.XY[rng.choice(deep, 5)] + rng.uniform(-2, 2, (5, 2))
    e = np.abs(sl.slope(lin, c) - np.array([[2.0, -1.0], [0.5, 3.0]])).max()
    check("slope of a known plane", e < 1e-8, f"off by {e:.1e}")

    # the predicted effect of moving a handle, against really moving it
    S, th = p.start("ee_k8"), rng.uniform(-0.3, 0.3, 16)
    a = vertex_gradient(p, rel.du(S, th), range(12))
    alpha, pred, real = sl.strengths(S, th), [], []
    g = sl.position_gradient(S, th, a, sl.XY[S])
    for i in range(8):
        near = [v for v in rel.cand[np.argsort(np.linalg.norm(sl.XY[rel.cand] - sl.XY[S[i]], axis=1))[1:7]] if v not in S]
        for v in near:
            new = S[:i] + [int(v)] + S[i + 1:]
            pred.append(g[i] @ (sl.XY[v] - sl.XY[S[i]]))
            real.append(a @ (full(p, rel.K[:, new] @ alpha) - full(p, rel.K[:, S] @ alpha)))
    r = np.corrcoef(pred, real)[0, 1]
    check("position gradient", r > 0.95 and 0.8 < np.polyfit(real, pred, 1)[0] < 1.2,
          f"correlation {r:.3f}, slope {np.polyfit(real, pred, 1)[0]:.2f} over {len(real)} one-vertex moves")

    # and on the image loss itself: one small slide of all handles lowers it
    def loss(S, th):
        with torch.no_grad():
            return float(sum(p.image_loss(R.T(rel.du(S, th)), v)[0] for v in range(12)))
    moved = {}
    for sign in (1, -1):
        c2 = sl.inside(sl.XY[S] - sign * 1.5 * sl.edge * g / np.linalg.norm(g, axis=1)[:, None])
        new = sl.snap(c2)
        moved[sign] = loss(new, sl.carry(S, th, new, "strength"))
    check("sliding lowers the image loss", moved[1] < loss(S, th) < moved[-1],
          f"{loss(S, th):.0f} -> {moved[1]:.0f} (opposite way {moved[-1]:.0f})")

    A, B = int(rel.cand[len(rel.cand) // 2]), None
    B = int(rel.cand[np.argsort(np.linalg.norm(sl.XY[rel.cand] - sl.XY[A], axis=1))[1]])
    mid, d = (sl.XY[A] + sl.XY[B]) / 2, sl.XY[B] - sl.XY[A]
    same = sl.snap(np.array([sl.XY[A], sl.XY[A]]), None, np.array([[1.0, 0], [2.0, 0]]))
    good = (sl.snap(sl.XY[S]) == list(S) and sl.snap([mid], [A]) == [A] and sl.snap([mid], [B]) == [B]
            and sl.snap([sl.XY[A] + 0.95 * d], [A]) == [B] and same[1] == A and same[0] != A
            and sl.snap(np.array([sl.XY[A] + 0.2 * d, sl.XY[A]]))[1] == A)
    many = sl.snap(np.repeat(sl.XY[[A]], 16, 0) + rng.normal(0, 1, (16, 2)))
    check("snapping and ties", good and len(set(many)) == 16 and set(many) <= set(rel.cand.tolist()),
          "stays at a midpoint, moves past it, stronger wins a tie, 16 handles on one spot get 16 vertices")

    d = np.abs(sl.carry(S, th, list(S), "strength") - th).max(), np.abs(sl.carry(S, th, list(S), "shape") - th).max()
    check("no move changes nothing", max(d) < 1e-8, f"factors off by {max(d):.1e}")

    hidden = p.start("ee_k4")
    target = rel.split(rel.du(hidden, rng.uniform(-0.3, 0.3, 8)))
    found = sl.select(target, 4)
    left = np.linalg.norm(rel.split(rel.du(found, rel.refit(found, target))) - target) / np.linalg.norm(target)
    check("select finds hidden handles", left < 0.1, f"{len(set(found) & set(hidden))}/4 found, {100 * left:.1f}% of the change missed")
    print(args.shape, "PASS" if ok else "FAIL")
    raise SystemExit(not ok)


def cmd_plot(args):
    """Final depth error per method, mean of seeds 0 and 1, against the baselines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = R.ROOT / "results"
    load = lambda n: [json.loads(x) for x in (res / n).read_text(encoding="utf-8").splitlines()]  # noqa: E731
    err = {}
    for r in load("sliding_prototype.jsonl"):
        err.setdefault((r["shape"], f"{r['start']}_k{r['k']}", r["mode"]), []).append(r["error"])
    for r in load("relocation_prototype.jsonl") + load("sliding_prototype_baselines_seed1.jsonl"):
        if r["noise"] == 0:
            err.setdefault((r["shape"], r["start"], r["mode"]), []).append(r["error"])
    rows = [("fps", "fixed", "FPS, fixed", "#9a9a96"), ("ee", "fixed", "expected error, fixed", "#9a9a96"),
            ("fps", "relocate", "FPS + jumps only", "#2a78d6"), ("fps", "full", "FPS + full loop", "#2a78d6"),
            ("refdriven", "full", "reference-driven + full loop", "#eb6834"), ("refdriven", "fixed", "reference-driven, fixed", "#eb6834")]
    shapes = ["killer_whale", "avocado", "lime", "blub", "kiwi"]
    fig, axes = plt.subplots(2, 6, figsize=(16, 5.6), sharey=True)
    for line, k in zip(axes, (4, 8)):
        for ax, shape in zip(line, ["mean"] + shapes):
            v = [np.mean([err[s, f"{a}_k{k}", m] for s in (shapes if shape == "mean" else [shape])]) for a, m, _, _ in rows]
            ax.barh(range(len(rows)), v, color=[c for *_, c in rows], height=0.7)
            for y, x in enumerate(v):
                ax.text(x, y, f" {x:.1f}", va="center", fontsize=8)
            ax.set_xlim(0, max(v) * 1.2)
            ax.set_yticks(range(len(rows)), [n for _, _, n, _ in rows])
            ax.set_title(f"{'mean of 5' if shape == 'mean' else shape.replace('_', ' ')}, {k} per sheet"
                         + (" (tuned on)" if shape in ("blub", "kiwi") else ""), fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].invert_yaxis()
    fig.supxlabel("depth error after 400 steps (px), reference = renders of the real shape", fontsize=9)
    fig.tight_layout()
    fig.savefig(res / "sliding_prototype.png", dpi=110)


def cmd_summary(args):
    """Tables and figure of the fixed runs of one method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = R.ROOT / "results" / f"refdriven_test{'' if args.method == 'P3' else '_P1P2'}.jsonl"
    runs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    runs = [r for r in runs if r.get("method", "P3") == args.method]
    shapes, ks = ["killer_whale", "avocado", "lime", "blub", "kiwi"], (4, 8, 16)
    rows = [("fps", "FPS", "#257de0", "-"), ("ee", "expected error", "#00b894", "-"),
            ("refdriven", "reference-driven", "#f47230", "-"), ("gtopt", "GT-optimized (yardstick)", "#8a8a86", "--")]
    get = lambda q, s, k, a, m="fixed": np.array([r[q] for r in sorted(runs, key=lambda r: r["seed"])  # noqa: E731
                                                  if (r["shape"], r["k"], r["start"], r["mode"]) == (s, k, a, m)])
    print(f"{len(runs)} runs, C++ and torch differ by at most {max(abs(r['error'] - r['error_cpp']) for r in runs):.3f} px")
    for q in ("error", "oracle_start"):
        print(q, [a for a, *_ in rows])
        for k in ks:
            for s in shapes:
                v = [get(q, s, k, a) for a, *_ in rows]
                print(f"  k{k:<2d} {s:12s}", "  ".join(f"{x.mean():5.2f} ({x.min():5.2f}-{x.max():5.2f})" for x in v), f"n {[len(x) for x in v]}")
            for name, group in (("mean of 5", shapes), ("held-out 3", shapes[:3])):
                print(f"  k{k:<2d} {name:12s}", "  ".join(f"{np.mean([get(q, s, k, a).mean() for s in group]):5.2f}" for a, *_ in rows))
    for k in ks:
        d = {b: np.concatenate([get("error", s, k, "refdriven") - get("error", s, k, b) for s in shapes]) for b in ("fps", "ee", "gtopt")}
        print(f"  k{k:<2d} reference-driven lower than", {b: f"{(x < 0).sum()}/{len(x)}, worst {x.max():+.2f} px" for b, x in d.items()})
    for r in (r for r in runs if r["mode"] == "full" and r["start"] == "refdriven"):
        same = get("error", r["shape"], r["k"], "refdriven")[r["seed"]]
        print(f"  loop, k{r['k']} {r['shape']:12s} seed {r['seed']}: reference-driven fixed {same:.2f}, + full loop {r['error']:.2f}")
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.6), sharex=True, sharey=True)
    for ax, s in zip(axes, ["mean"] + shapes):
        for a, name, color, style in rows:
            y = np.array([[get("error", t, k, a).mean() for k in ks] for t in (shapes if s == "mean" else [s])]).mean(0)
            ax.plot(range(3), y, style, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.2, label=name)
            if s != "mean":
                v = [get("error", s, k, a) for k in ks]
                ax.vlines(range(3), [x.min() for x in v], [x.max() for x in v], color=color, lw=1)
        ax.set_xticks(range(3), ks)
        ax.set_title("mean of 5 shapes" if s == "mean" else s.replace("_", " "), fontsize=10)
        ax.set_xlabel("handles per sheet")
        ax.grid(axis="y", color="0.92")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel(f"{args.method}: depth error after 400 steps (px)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(R.ROOT / "results" / f"refdriven_test{'' if args.method == 'P3' else '_' + args.method}.png", dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test").add_argument("--shape", required=True)
    sub.add_parser("plot")
    sub.add_parser("summary").add_argument("--method", choices=["P1", "P2", "P3"], default="P3")
    r = sub.add_parser("run")
    r.add_argument("--shape", required=True)
    r.add_argument("--method", choices=["P1", "P2", "P3"], default="P3")
    r.add_argument("--k", type=int, nargs="+", default=[4, 8], help="handles per sheet")
    r.add_argument("--starts", nargs="+", default=["refdriven"], choices=["refdriven", "fps", "ee", "gtopt"])
    r.add_argument("--modes", nargs="+", default=["fixed", "slide", "full"], choices=["fixed", "slide", "full"])
    r.add_argument("--seeds", type=int, nargs="+", default=[0])
    r.add_argument("--map-steps", type=int, default=40)
    r.add_argument("--speed", type=float, default=0.3, help="largest usual slide per step, mean edges")
    r.add_argument("--keep", choices=["shape", "strength"], default="shape", help="what a slide to a new vertex preserves")
    r.add_argument("--warmup", type=int, default=20, help="steps before sliding starts")
    r.add_argument("--jump-from", type=int, default=80)
    r.add_argument("--jump-every", type=int, default=20)
    r.add_argument("--step", type=float, default=0.1)
    r.add_argument("--min-gain", type=float, default=0.1)
    r.add_argument("--decay", type=float, default=0.96)
    r.add_argument("--out", required=True)
    r.add_argument("--resume", action="store_true", help="skip runs already in --out (same settings assumed)")
    q = sub.add_parser("place")
    q.add_argument("--shape", required=True)
    q.add_argument("--method", choices=["P1", "P2", "P3"], default="P3")
    q.add_argument("--k", type=int, nargs="+", default=[4, 8, 16])
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--map-steps", type=int, default=40)
    args = ap.parse_args()
    {"test": cmd_test, "run": cmd_run, "place": cmd_place, "plot": cmd_plot, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
