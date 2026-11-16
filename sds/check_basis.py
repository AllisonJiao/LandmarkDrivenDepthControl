"""Checks the handle response matrix D against the C++ solver itself.

For random factors on automatically placed handles (one of them an anchor),
every method must give the same du from D r as from its own solve, and
HandleModel must give the same heights as the solver's exported h.

  python check_basis.py --scene ../scripts/data/ellipse_nb120.json
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from handle_model import METHODS, HandleModel, compute_basis, load_basis, place_handles
from scene import Scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--k", type=int, default=4, help="handles per sheet")
    ap.add_argument("--radius", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scene = Scene(args.scene)
    rng = np.random.default_rng(args.seed)
    vertices = place_handles(scene, args.k, args.seed)
    factors = rng.uniform(0.6, 1.6, len(vertices))
    anchors = np.zeros(len(vertices), dtype=bool)
    anchors[0] = True

    work = Path(tempfile.mkdtemp(prefix="mm_check_basis_"))
    with open(args.scene) as f:
        d = json.load(f)
    d["landmarks"] = [{"vertex": int(v), "factor": float(fk), "anchor": bool(a)}
                      for v, fk, a in zip(vertices, factors, anchors)]
    with open(work / "input.json", "w") as f:
        json.dump(d, f)

    paths = compute_basis(work / "input.json", METHODS, args.radius, out_dir=work)
    print(f"{scene.n} vertices, {len(vertices)} handles (1 anchor), files in {work}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    worst = 0.0
    for method, (basis_path, result_path) in paths.items():
        basis = load_basis(basis_path)
        out = Scene(result_path)
        z = out.V_input[:, 2]
        u0 = np.sign(z) * z**2  # app units, as the solver sees them
        r = (basis.factors**2 - 1) * u0[basis.vertices]
        du_cli = out.fields["du"]
        du_D = basis.D @ r
        err_du = np.abs(du_D - du_cli).max() / np.abs(du_cli).max()
        at_handles = np.abs(du_D[basis.vertices] - r).max() / np.abs(r).max()

        model = HandleModel(scene, basis, device=device)
        h_model = scene.to_original_heights(model.heights().detach().cpu().numpy())
        err_h = np.abs(h_model - out.fields["h"]).max() / np.abs(out.fields["h"]).max()
        worst = max(worst, err_du, err_h)
        print(f"{method}: |D r - du| / max|du| = {err_du:.1e}   at handles |D r - r| = "
              f"{at_handles:.1e}   heights {err_h:.1e}   landmark err {model.landmark_error():.1e}")
    print("OK" if worst < 1e-5 else f"MISMATCH (worst {worst:.1e})")


if __name__ == "__main__":
    main()
