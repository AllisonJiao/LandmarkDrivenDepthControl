"""Replay the soft-edge FPS comparison without diffusion or a CLI build."""
import csv
import json
from pathlib import Path
import numpy as np
import evaluate as ev
from local_metrics import LocalMetrics
from scene import Scene

OUT = Path(ev.ROOT) / "results" / "local_shape"
SHAPES = ("avocado", "blub", "killer_whale", "kiwi", "lime")


def reconstructions(shape):
    root = Path(ev.TARGETS) / shape
    runs = Path(ev.RUNS) / "soft_edges" / shape
    scene = Scene(root / "scene.json")
    t = ev.Target(shape)
    gt, valid = ev.gt_heights(scene, t, ev.z_offset(t)[0])
    sets = {}
    for method, k in (("P3", 4), ("P3", 8), ("P3", 16), ("P2", 8)):
        path = root / "basis" / f"fps_k{k}" / f"basis_{method}.json"
        D, v = ev.load_basis(path)
        sets[method, k] = path, D, v
    union = np.unique(np.concatenate([v for _, _, v in sets.values()]))
    for (method, k), (path, D, v) in sets.items():
        table = "sds_p3_handles.csv" if method == "P3" else "sds_p2_p3.csv"
        with open(runs / table) as stream:
            rows = [r for r in csv.DictReader(stream) if r["method"] == method
                    and r["handles"] == f"fps_k{k}"]
        if sorted((r["condition"], r["seed"]) for r in rows) != [
                ("default", ""), ("oracle", ""), ("sds", "0"), ("sds", "1")]:
            raise ValueError(f"Incomplete comparison for {path}")
        for r in rows:
            cond, seed = r["condition"], r["seed"]
            if cond == "sds":
                run = json.loads((runs / f"{method}_fps_k{k}_seed{seed}" / "run.json").read_text())
                if (run["basis_sha256"] != ev._file_sha(path) or run["handles"] != v.tolist()
                        or run["method"] != method or str(run["seed"]) != seed):
                    raise ValueError(f"Run mismatch for {path}")
                f = np.array(run["factors"])
            else:
                # The archived oracle factors are rounded to five decimal places.
                f = np.array(json.loads(r["factors"]))
            u = scene.u0 + D @ ((f*f-1)*scene.u0[v])
            h = np.sign(u)*np.sqrt(abs(u))
            depth = ev.depth_error(scene, h, gt, valid, t.max_thickness)["mean_px"]
            if not np.isclose(depth, float(r["depth_px"]), atol=0.01):
                raise ValueError(f"Depth mismatch for {path} {cond} {seed}: {depth}")
            key = dict(shape=shape, method=method, per_sheet=k, condition=cond, seed=seed)
            yield scene, gt, valid, union, v, h, depth, key


def score(shape):
    local = None
    for scene, gt, valid, union, v, h, depth, meta in reconstructions(shape):
        if local is None:
            local = LocalMetrics(scene, gt, valid, union)
        details = local.details(h)
        for scope in ("fixed", "active"):
            subset = details if scope == "fixed" else [d for d in details if d["vertex"] in v]
            key = dict(**meta, scope=scope)
            yield (dict(**key, depth_px=depth, sites=len(subset), **local.summarize(subset)),
                   [dict(**key, **d) for d in subset])


def write(name, rows):
    with open(OUT / name, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    scores, sites = [], []
    for name in SHAPES:
        for summary, details in score(name):
            scores.append(summary)
            sites.extend(details)
    write("scores.csv", scores)
    write("sites.csv", sites)
