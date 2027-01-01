"""Replay k8 and match post-processing to each final in-loop pressure energy."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from compare_pressure_pairs import load_pair, METRICS, REPORT, ev, Scene, LocalMetrics
from pressure_study import operators
from run_pressure_pairs import pairs
from config import file_hash

OUT = REPORT.parent / "pressure_sweep"
WEIGHTS = (1, 5, 10, 20)


def match(G, Q, r, target):
    """Minimize squared u movement at the specified pressure-energy ceiling."""
    original = r @ Q @ r
    if target > original:
        return None  # A positive smoothing penalty cannot increase pressure.
    if target == original:
        return r.copy(), 0.
    if target <= 0:
        raise ValueError("Expected positive final pressure")
    def fit(log_alpha):
        return np.linalg.solve(G + np.exp(log_alpha)*Q, G @ r)
    def diff(log_alpha):
        x = fit(log_alpha)
        return x @ Q @ x - target
    root = brentq(diff, -50, 50)
    x = fit(root)
    np.testing.assert_allclose(x @ Q @ x, target, rtol=1e-8, atol=1e-12)
    return x, np.exp(root)


def evaluate(weight, shape, k, seed, src, dst, cache):
    a,b = load_pair(src, dst, weight)
    assert file_hash(a["scene"]) == a["scene_sha256"]
    assert file_hash(a["basis_file"]) == a["basis_sha256"]
    assert k == 8 and a["seed"] == seed and a["shape"] == shape
    with (dst/"log.csv").open() as f:
        log = list(csv.DictReader(f))
    assert len(log) == 400 and float(log[0]["pressure_energy"]) == 0
    assert all(np.isfinite(float(row["pressure_energy"])) for row in log)
    if shape not in cache:
        s = Scene(a["scene"])
        target = ev.Target(shape)
        gt,valid = ev.gt_heights(s, target, ev.z_offset(target)[0])
        _,sites = ev.load_basis(Path(ev.TARGETS)/shape/"basis/fps_k16/basis_P3.json")
        D,v = ev.load_basis(a["basis_file"])
        G,penalties = operators(s,D)
        Q = penalties["magnitude"]/s.M[s.interior].sum()
        cache[shape] = s,gt,valid,target.max_thickness,LocalMetrics(s,gt,valid,sites),D,v,G,Q
    s,gt,valid,thickness,local,D,v,G,Q = cache[shape]
    assert a["handles"] == v.tolist() and len(v) == 16
    r,x = [(np.square(rec["factors"])-1)*s.u0[v] for rec in (a,b)]
    post = match(G,Q,r,x@Q@x)
    solutions = [("original",r,""),("in_loop",x,"")]
    if post is not None:
        solutions.append(("post",*post))
    for mode,y,alpha in solutions:
        u = s.u0 + D @ y
        h = np.sign(u)*np.sqrt(abs(u))
        factors_sq = 1+y/s.u0[v]
        assert np.min(factors_sq) >= ev.F_MIN**2 and not (s.u0*u < 0).any()
        mass = s.M[s.interior]
        dp = (s.L @ (D@y))[s.interior] / mass
        energy = np.average(dp*dp, weights=mass)
        np.testing.assert_allclose(energy, y@Q@y, rtol=1e-8)
        yield dict(shape=shape,seed=seed,weight=weight,mode=mode,matched=post is not None,
                   depth_px=ev.depth_error(s,h,gt,valid,thickness)["mean_px"],
                   **local.summarize(local.details(h)),
                   pressure_mean_sq=energy,reduction_pct=100*(1-energy/(r@Q@r)),
                   change_pct=100*np.sqrt((y-r)@G@(y-r)/(r@G@r)),
                   post_alpha=alpha, factors=json.dumps(np.sqrt(factors_sq).tolist()))


def collect():
    cache = {}
    for w in WEIGHTS:
        for args in pairs(w,(8,)):
            if (args[-1]/"run.json").exists():
                yield from evaluate(w,*args,cache)


def summary(rows, matched=True):
    for weight in WEIGHTS:
        for shape in ("both","lime","blub"):
            sub = [r for r in rows if r["weight"]==weight and shape in (r["shape"],"both")]
            for mode in (("original","in_loop","post") if matched else ("original","in_loop")):
                subset = [r for r in sub if r["mode"]==mode and (not matched or r["matched"])]
                if subset:
                    yield dict(weight=weight,shape=shape,mode=mode,n=len(subset),
                               **{m:np.mean([r[m] for r in subset]) for m in
                                  (*METRICS,"reduction_pct","change_pct")})


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows = list(collect())
    for r in summary(rows):
        if r["shape"]=="both":
            print(r["weight"],r["mode"],r["n"],*[round(r[m],3) for m in (*METRICS,"reduction_pct")])
    if sum(r["mode"]=="in_loop" for r in rows)!=16:
        raise SystemExit("Incomplete sweep")
    OUT.mkdir(parents=True,exist_ok=True)
    save("matched.csv",rows)
    save("summary.csv", list(summary(rows)))
    save("all_runs.csv", list(summary(rows,matched=False)))
