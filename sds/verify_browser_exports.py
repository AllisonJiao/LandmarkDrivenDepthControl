"""Compare Export for SDS downloads with the archived Python pressure sweep."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def verify(shape, seed, k, files):
    target = ROOT / "targets" / shape
    scene = json.loads((target / "scene.json").read_text())
    basis = json.loads((target / f"basis/fps_k{k}/basis_P3.json").read_text())
    with (ROOT / "results/local_shape/fixed_pressure/fits.csv").open() as f:
        rows = {int(r["reduction_pct"]): r for r in csv.DictReader(f)
                if r["shape"] == shape and int(r["per_sheet"]) == k and int(r["seed"]) == seed}
    h0 = np.asarray(scene["V"])[:, 2]
    u0 = h0 * abs(h0)
    ids = basis["handles"]
    D = np.asarray(basis["D"]).T
    interior = np.ones(len(h0), dtype=bool)
    interior[scene["fixed"]] = False
    mass = np.asarray(scene["M"])[interior]
    seen = {}
    for path in files:
        fit = json.loads(path.read_text())
        pct = round(fit["pressure_reduction_pct"])
        row = rows[pct]
        np.testing.assert_array_equal(fit["F"], scene["F"])
        np.testing.assert_array_equal(fit["V"], scene["V"])
        handles = fit["landmarks"]
        np.testing.assert_array_equal([lm["vertex"] for lm in handles], ids)
        factors = np.asarray(json.loads(row["factors"]))
        u = u0 + D @ ((factors**2 - 1) * u0[ids])
        h = np.sign(u) * np.sqrt(abs(u))
        error = np.abs(h - fit["h"])
        energy = np.average(np.square(fit["dp"])[interior], weights=mass)
        reduction = 100 * (1 - energy / float(rows[0]["pressure_mean_sq"]))
        print(f"{shape} seed {seed} {pct:2}% max {error.max():.3g} px, "
              f"rms {np.sqrt(np.mean(error**2)):.3g} px, energy reduction {reduction:.9f}%")
        np.testing.assert_allclose(reduction, pct, atol=1e-6, rtol=0)
        np.testing.assert_allclose([lm["factor"] for lm in handles], factors, atol=1e-7, rtol=0)
        np.testing.assert_allclose(fit["h"], h, atol=1e-5, rtol=0)
        if pct in seen:
            np.testing.assert_array_equal(seen[pct], fit["h"])
        seen[pct] = fit["h"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape")
    parser.add_argument("seed", type=int)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--per-sheet", type=int, default=8)
    args = parser.parse_args()
    verify(args.shape, args.seed, args.per_sheet, args.files)
