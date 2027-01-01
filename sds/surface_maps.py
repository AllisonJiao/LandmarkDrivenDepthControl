"""Build the offline surface viewer and fixed-site SDS minus depth-oracle table."""
import csv
import json
from pathlib import Path
import numpy as np
from local_metrics import LocalMetrics
from score_local import OUT, SHAPES, reconstructions, write

HERE = Path(__file__).parent
METRICS = ("depth_px", "relief_rmse_px", "normal_mae_deg")


def array(a):
    return [round(float(x), 5) if np.isfinite(x) else None for x in np.ravel(a)]


def surface(s, h, handles, details, summary):
    sign = np.sign(s.h0)
    du = h * abs(h) - s.u0
    dp = -sign * (s.L @ du) / s.M
    dp[s.is_fixed] = 0
    dh = sign * (h - s.h0) * s.R
    fields = [array([r[k] for r in details]) for k in ("relief_delta_px", "normal_deg")]
    fields += [array(dp), array(dh)]
    return dict(h=array(h), v=handles.tolist(), fields=fields, scores=[summary[m] for m in METRICS])


def build(shape, rows):
    local = None
    for s, gt, valid, union, handles, h, depth, key in reconstructions(shape):
        if key["method"] != "P3":
            continue
        if local is None:
            local = LocalMetrics(s, gt, valid, range(s.n))
            obj = dict(xy=array(s.V[:, :2]), faces=s.F.ravel().tolist(), runs={})
        details = local.details(h)
        summary = local.summarize([details[i] for i in union])
        summary["depth_px"] = depth
        archived = next(r for r in rows if all(r[k] == str(x) for k,x in key.items()))
        for m in METRICS:
            np.testing.assert_allclose(summary[m], float(archived[m]), atol=1e-7)
        name = key["condition"] + key["seed"]
        obj["runs"].setdefault(name, []).append(surface(s, h, handles, details, summary))
    return obj


def gaps(rows):
    for shape in (*SHAPES, "mean"):
        for k in ("4","8","16"):
            subset = [r for r in rows if r["per_sheet"] == k and shape in ("mean", r["shape"])]
            result = dict(shape=shape, per_sheet=k)
            for m in METRICS:
                for c in ("default", "sds", "oracle"):
                    result[c+"_"+m] = np.mean([float(r[m]) for r in subset if r["condition"] == c])
                result["gap_"+m] = result["sds_"+m] - result["oracle_"+m]
            yield result


def viewer(data, out):
    template = (HERE / "surface_view.html").read_text(encoding="utf8")
    page = template.replace("/*RENDER*/", (HERE / "surface_render.js").read_text(encoding="utf8"))
    page = page.replace("/*DATA*/", json.dumps(data, separators=(",", ":"), allow_nan=False))
    out.write_text(page, encoding="utf8")


if __name__ == "__main__":
    with open(OUT / "scores.csv") as file:
        rows = [r for r in csv.DictReader(file) if r["scope"] == "fixed" and r["method"] == "P3"]
    data = {shape: build(shape, rows) for shape in SHAPES}
    write("gaps.csv", list(gaps(rows)))
    viewer(data, OUT / "surfaces.html")
