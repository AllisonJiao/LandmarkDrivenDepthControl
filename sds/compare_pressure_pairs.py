"""Compare the saved P3 pressure runs with matched SDS and post-fit adjustments."""
import csv
import json
from pathlib import Path
import numpy as np
from pressure_study import operators, smooth
from run_pressure_pairs import pairs, WEIGHT
from score_local import OUT, ev, Scene, LocalMetrics

REPORT = OUT / "pressure_pairs"
METRICS = ("depth_px", "relief_rmse_px", "normal_mae_deg", "pressure_mean_sq")
METHODS = ("original", "post10", "post25", "in_loop")


def load_pair(src, dst, weight=WEIGHT):
    a,b = [json.loads((directory/"run.json").read_text()) for directory in (src,dst)]
    for field in ("basis_sha256","scene_sha256","method","seed","handles","anchors",
                  "shape","prompts","iters","average_last","reg","cfg","lr","views_per_step"):
        if a[field] != b[field]:
            raise ValueError(f"{dst}: unmatched {field}")
    aa = dict(shared_scale=False, t_min=.02, t_max_end=.5)
    aa.update(a["args"])
    for key in set(aa) | set(b["args"]):
        if key not in {"config","config_sha256","out","pressure_reg"}:
            assert aa.get(key) == b["args"].get(key), (key, aa.get(key), b["args"].get(key))
    assert b["pressure_reg"] == weight and not a.get("pressure_reg", 0)
    assert len(b["loss"]) == b["iters"] == 400
    return a,b


def compare(shape, k, seed, src, dst, cache):
    a,b = load_pair(src,dst)
    if shape not in cache:
        target = ev.Target(shape)
        s = Scene(a["scene"])
        gt, valid = ev.gt_heights(s, target, ev.z_offset(target)[0])
        _, sites = ev.load_basis(Path(ev.TARGETS)/shape/"basis/fps_k16/basis_P3.json")
        cache[shape] = s, gt, valid, target.max_thickness, LocalMetrics(s,gt,valid,sites)
    s,gt,valid,thickness,local = cache[shape]
    D,v = ev.load_basis(a["basis_file"])
    assert set(v) <= {x[0] for x in local.patches}
    assert v.tolist() == a["handles"]
    G,Q = operators(s,D)
    def targets(rec):
        return (np.square(rec["factors"])-1)*s.u0[v]
    r = targets(a)
    edits = (r, smooth(G,Q["magnitude"],r,.1), smooth(G,Q["magnitude"],r,.25), targets(b))
    for mode, x in zip(METHODS,edits):
        u = s.u0 + D@x
        h = np.sign(u)*np.sqrt(abs(u))
        depth = ev.depth_error(s,h,gt,valid,thickness)["mean_px"]
        assert (1+x/s.u0[v]).min() > 0
        yield dict(shape=shape, per_sheet=k, seed=seed, mode=mode,
                   depth_px=depth, **local.summarize(local.details(h)),
                   pressure_mean_sq=(x@Q["magnitude"]@x)/s.M[s.interior].sum(),
                   relative_change=np.sqrt((x-r)@G@(x-r)/(r@G@r)),
                   crossings=int((u*s.u0<0).sum()),
                   factors=json.dumps(np.sqrt(1+x/s.u0[v]).tolist()))


def summarize(rows):
    for group in ("both", "lime", "blub", 4, 8, 16):
        subset = [r for r in rows if group in ("both",r["shape"],r["per_sheet"])]
        def matrix(mode):
            return np.array([[r[m] for m in METRICS] for r in subset if r["mode"]==mode])
        for mode in METHODS:
            x = matrix(mode)
            result = dict(group=group,mode=mode,n=len(x),**dict(zip(METRICS,x.mean(0))))
            for ref in ("original","post10","post25"):
                delta = x - matrix(ref)
                for j, m in enumerate(METRICS):
                    result[f"{m}_delta_vs_{ref}"] = delta[:,j].mean()
                    result[f"{m}_wins_vs_{ref}"] = int((delta[:,j]<0).sum())
                result[f"wins_all_vs_{ref}"] = int((delta[:,:3]<0).all(1).sum())
            yield result


def save(name, rows):
    with (REPORT/name).open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect():
    cache = {}
    rows = []
    for args in pairs():
        if (args[-1]/"run.json").exists():
            rows.extend(compare(*args,cache))
    with (OUT/"pressure.csv").open() as f:
        archive = {(r["shape"],int(r["per_sheet"]),int(r["seed"]),float(r["fraction"])):r
                   for r in csv.DictReader(f) if r["condition"]=="sds" and r["method"]=="P3"
                   and r["penalty"] in ("original","magnitude")}
    for r in rows:
        if r["mode"]=="in_loop":
            continue
        ref = archive[r["shape"],r["per_sheet"],r["seed"],round(r["relative_change"],2)]
        for m in METRICS[:3]:
            np.testing.assert_allclose(float(ref[m]),r[m], atol=1e-6)
    return rows


if __name__ == "__main__":
    rows = collect()
    for r in rows:
        print(r["shape"],r["per_sheet"],r["seed"],r["mode"],*[round(r[m],3) for m in METRICS])
    if len(rows)!=48:
        raise SystemExit(f"{len(rows)//4}/12 matched runs complete")
    REPORT.mkdir(parents=True,exist_ok=True)
    save("paired.csv", rows)
    save("summary.csv", list(summarize(rows)))
