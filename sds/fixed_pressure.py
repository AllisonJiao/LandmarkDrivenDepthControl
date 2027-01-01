"""Fixed pressure-energy reductions for the archived soft-edge P3 experiments."""
import csv
import json
from pathlib import Path
import numpy as np
from score_local import OUT, SHAPES, reconstructions, LocalMetrics, ev
from pressure_study import operators
from pressure_sweep import match

DEST = OUT / "fixed_pressure"
LEVELS = range(0,61,10)
METRICS = ("depth_px","relief_rmse_px","normal_mae_deg")


def sweep(shape):
    cache = {}
    for s,gt,valid,sites,v,h,depth,key in reconstructions(shape):
        if key["method"] != "P3" or key["condition"] != "sds":
            continue
        if not cache:
            local = LocalMetrics(s,gt,valid,sites)
            thickness = ev.Target(shape).max_thickness
        k = key["per_sheet"]
        if k not in cache:
            D,ids = ev.load_basis(Path(ev.TARGETS)/shape/f"basis/fps_k{k}/basis_P3.json")
            np.testing.assert_array_equal(v, ids)
            G,energies = operators(s,D)
            cache[k] = D,G,energies["magnitude"]/s.M[s.interior].sum()
        D,G,Q = cache[k]
        r = np.linalg.lstsq(D,h*abs(h)-s.u0,rcond=None)[0]
        np.testing.assert_allclose(D@r,h*abs(h)-s.u0,atol=1e-10)
        e0 = r@Q@r
        for pct in LEVELS:
            x,alpha = match(G,Q,r,e0*(1-pct/100))
            du = D@x
            mass = s.M[s.interior]
            dp = (s.L@du)[s.interior]/mass
            e = np.average(dp**2,weights=mass)
            np.testing.assert_allclose(e/e0,1-pct/100,atol=1e-9,rtol=0)
            u = s.u0+du
            factors_sq = 1+x/s.u0[v]
            assert factors_sq.min() >= ev.F_MIN**2 and (s.u0*u>=0).all()
            z = np.sign(u)*np.sqrt(abs(u))
            row = dict(shape=shape,per_sheet=k,seed=key["seed"],reduction_pct=pct,
                       pressure_mean_sq=e,alpha=alpha,
                       movement_pct=100*np.sqrt((x-r)@G@(x-r)/(r@G@r)),
                       depth_px=ev.depth_error(s,z,gt,valid,thickness)["mean_px"],
                       **local.summarize(local.details(z)))
            if not pct:
                base = row.copy()
                np.testing.assert_allclose(depth,row["depth_px"],atol=1e-7)
            for m in METRICS:
                row["delta_"+m] = row[m]-base[m]
            yield dict(**row,factors=json.dumps(np.sqrt(factors_sq).tolist()))


def summarize(rows):
    groups = {"overall":rows}
    for k in (4,8,16):
        groups[f"k{k}"] = [r for r in rows if r["per_sheet"]==k]
    for shape in SHAPES:
        groups[shape] = [r for r in rows if r["shape"]==shape]
        for k in (4,8,16):
            groups[f"{shape}_k{k}"] = [r for r in groups[shape] if r["per_sheet"]==k]
    # Exploratory rule chosen after reviewing the fixed settings.
    groups["adaptive_30_50_50"] = [r for r in rows if
        r["reduction_pct"] == (30 if r["per_sheet"]==4 else 50)]
    for name,subset in groups.items():
        for pct in (("mixed",) if name.startswith("adaptive") else LEVELS):
            a = [r for r in subset if pct=="mixed" or r["reduction_pct"]==pct]
            d = np.array([[r["delta_"+m] for m in METRICS] for r in a])
            yield dict(group=name,reduction_pct=pct,n=len(a),
                       **{m:np.mean([r[m] for r in a]) for m in (*METRICS,"movement_pct")},
                       **{"delta_"+m:v for m,v in zip(METRICS,d.mean(0))},
                       **{"wins_"+m:v for m,v in zip(METRICS,(d<0).sum(0))},
                       joint_wins=int((d<0).all(1).sum()),worst_depth_delta=d[:,0].max(),
                       depth_over_1px=int((d[:,0]>1).sum()),median_depth_delta=np.median(d[:,0]))


def save(name,rows):
    with (DEST/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    rows = [r for shape in SHAPES for r in sweep(shape)]
    assert len(rows)==210
    with (OUT/"scores.csv").open() as f:
        archive={(r["shape"],int(r["per_sheet"]),r["seed"]):r for r in csv.DictReader(f)
                 if r["method"]=="P3" and r["condition"]=="sds" and r["scope"]=="fixed"}
    for r in rows:
        if r["reduction_pct"]==0:
            ref=archive[r["shape"],r["per_sheet"],r["seed"]]
            np.testing.assert_allclose([r[m] for m in METRICS],[float(ref[m]) for m in METRICS],atol=1e-7)
    DEST.mkdir(parents=True,exist_ok=True)
    save("fits.csv",rows)
    stats=list(summarize(rows))
    save("summary.csv",stats)
    for r in stats[:28]:
        print(r["group"],r["reduction_pct"],*[round(r[m],3) for m in METRICS],
              *[r["wins_"+m] for m in METRICS],r["joint_wins"],round(r["worst_depth_delta"],2),r["depth_over_1px"])
