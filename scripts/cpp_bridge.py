"""Runs the app's C++ solver (src/tools/landmark_cli.cpp, built by
build-web.sh into build/web/cli/) on a base scene and a handle set, and
returns its results as the Result / Fields of results.py, so the
plotting and metrics code works unchanged.

The C++ is the single implementation of the methods: whatever the app does
(including Part A's later changes, e.g. interior-row P3 or P3-R) is what the
figures show. Python only resolves handles, runs the CLI and converts units.

basis() returns each method's response matrix D (du = D r, final_task_division.md
A1) for the oracle and the optimizer.

The G2/P2 falloff radius is R_edges mean edge lengths, or R_px canvas pixels
when given (the same falloff on a coarse or a fine mesh).

Environment overrides: MM_NODE (node executable), MM_CLI (path to
landmark_cli.js).

  python cpp_bridge.py --scene data/ellipse_nb120.json --handles configs/ellipse_x1.5.json
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from common import ROOT, SOLVE_KEYS, load_base, read_json, write_json
from results import METHODS, Fields, Result
from handles import handle_depths, handle_factors, load_handles, resolve_vertices

CLI = Path(os.environ.get("MM_CLI", ROOT / "build" / "web" / "cli" / "landmark_cli.js"))
NODE = os.environ.get("MM_NODE", "node")


class CppSolverError(RuntimeError):
    pass


def check_cli():
    if not CLI.exists():
        raise CppSolverError(f"{CLI} not found: run ./build-web.sh (it builds landmark_cli)")
    if shutil.which(NODE) is None and not Path(NODE).exists():
        raise CppSolverError(f"node not found ({NODE}); set MM_NODE, e.g. to emsdk's node.exe")


def fields_from_export(out):
    """Fields of an exported solve (app units) in normalized units: lengths
    / R, u-like fields / R^2, pressure unchanged. dp on the outline is NaN,
    as in the app's heat map."""
    f, R = out.fields, out.R
    du = f["du"] / R**2
    dp_rel = f["dp_out"] / out.c
    dp_rel = np.where(out.is_fixed, np.nan, dp_rel)
    max_h0 = np.abs(out.V_input[:, 2]).max()
    return Fields(
        u=out.u0 + du, h=f["h"] / R, du=du, dp=f["dp"],
        du_out=f["du_out"] / R**2, dp_out=f["dp_out"], dh_out=f["dh_out"] / R,
        dh_rel=f["dh_out"] / max_h0, dp_rel=dp_rel)


def _solve(scene_path, hs, work, methods, R_edges, R_px, weight, depth_override=None,
           basis=False):
    """Writes the base scene with the resolved handles into work/input.json and
    runs the CLI there. Returns (vertices, factors) of the handles."""
    check_cli()
    base = load_base(scene_path)
    vertices = resolve_vertices(base, hs)
    factors = handle_factors(base, vertices, handle_depths(hs, depth_override), hs.depth_unit)

    scene_json = {k: v for k, v in read_json(scene_path).items() if k not in SOLVE_KEYS}
    scene_json["landmarks"] = [
        {"vertex": int(v), "factor": float(f), "anchor": bool(h.anchor)}
        for v, f, h in zip(vertices, factors, hs.handles)]
    write_json(work / "input.json", scene_json)

    cmd = [NODE, str(CLI), "--scene", str(work / "input.json"), "--out-dir", str(work),
           "--prefix", "run", "--methods", ",".join(methods)]
    cmd += ["--radius-px", str(R_px)] if R_px is not None else ["--radius", str(R_edges)]
    if weight is not None:
        cmd += ["--weight", str(weight)]
    if basis:
        cmd += ["--basis"]
    # input="": give the CLI an empty pipe as stdin. Emscripten's NODERAWFS
    # can't stat the Windows NUL device, so an inherited NUL stdin (e.g.
    # from a non-interactive shell, or subprocess.DEVNULL) makes node die
    # with an unhandled ErrnoError before main() runs.
    proc = subprocess.run(cmd, capture_output=True, text=True, input="")
    if proc.returncode not in (0, 1):  # 1: some method failed, files still written
        raise CppSolverError(f"landmark_cli failed ({proc.returncode}):\n{proc.stderr}")

    want = [f"run_{m}.json" for m in methods] + ([f"basis_{m}.json" for m in methods]
                                                 if basis else [])
    missing = [name for name in want if not (work / name).exists()]
    if missing:
        raise CppSolverError(
            f"landmark_cli wrote no {', '.join(missing)} in {work} "
            f"(exit {proc.returncode}).\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return vertices, factors


def run(scene_path, hs, methods=METHODS, R_edges=4.0, weight=None, depth_override=None,
        keep_dir=None, R_px=None):
    """Solve one handle set under several methods with the C++ solver.

    Returns (out_scene, runs): out_scene is the first exported result loaded
    as a Scene; it carries the C++ operators (L, Voronoi M, component), so
    use it for operators() and metrics. runs is
    [(method, Result or None, Fields or None, error or None)].
    keep_dir: keep the CLI's input and outputs there instead of a temp dir."""
    work = Path(keep_dir) if keep_dir else Path(tempfile.mkdtemp(prefix="mm_cli_"))
    try:
        vertices, factors = _solve(scene_path, hs, work, methods, R_edges, R_px, weight,
                                   depth_override)
        out_scene, runs = None, []
        for method in methods:
            out = load_base(work / f"run_{method}.json")
            if out_scene is None:
                out_scene = out
            if not out.ok:
                runs.append((method, None, None, "C++ solve failed"))
                continue
            f = fields_from_export(out)
            # targets in u, normalized: (f^2 - 1) u0 at the handles
            r = (factors**2 - 1) * out.u0[vertices]
            settings = {"R_edges": out.radius, "R_norm": (out.radius_px or 0) / out.R,
                        "weight": out.weight}
            res = Result(method=method, du=f.du, vertices=vertices, r=r, settings=settings)
            runs.append((method, res, f, None))
        return out_scene, runs
    finally:
        if not keep_dir:
            shutil.rmtree(work, ignore_errors=True)


def basis(scene_path, hs, methods=METHODS, R_edges=4.0, R_px=None, weight=None,
          keep_dir=None):
    """Response matrix of each method for the handle set hs, from the C++ solver
    (landmark_cli --basis). Returns {method: (D, handle_ids)}: D is (n, k) with
    rows in the scene's vertex order and column j the du of a unit target at
    handle_ids[j] (the handle file's order), so for any factors f

        u = u0 + D r,   r_j = (f_j^2 - 1) u0[handle_ids[j]]

    in app units or in the scene's normalized units alike (D is unit-free).
    D doesn't depend on the factors, only on the handles, the method, the
    radius and the weight. Raises CppSolverError if a method can't be set up
    for these handles. keep_dir also keeps the basis_<method>.json files."""
    work = Path(keep_dir) if keep_dir else Path(tempfile.mkdtemp(prefix="mm_basis_"))
    try:
        vertices, _ = _solve(scene_path, hs, work, methods, R_edges, R_px, weight, basis=True)
        out = {}
        for method in methods:
            d = read_json(work / f"basis_{method}.json")
            D = np.asarray(d["D"], dtype=np.float64).reshape(d["k"], d["n"]).T
            ids = np.asarray(d["handles"], dtype=np.int64)
            if not np.array_equal(ids, vertices):
                raise CppSolverError(f"{method}: basis handles {ids} != resolved {vertices}")
            out[method] = (D, ids)
        return out
    finally:
        if not keep_dir:
            shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="run the C++ solver on a scene + handle file")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--handles", required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--R", type=float, default=4.0, help="G2/P2 radius in mean edge lengths")
    ap.add_argument("--R-px", type=float, default=None, help="G2/P2 radius in canvas pixels")
    ap.add_argument("--weight", type=float, default=None)
    ap.add_argument("--keep", default=None, help="keep the CLI files in this folder")
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    out, runs = run(args.scene, load_handles(args.handles), methods, args.R, args.weight,
                    keep_dir=args.keep, R_px=args.R_px)
    for method, res, f, err in runs:
        if f is None:
            print(f"{method}: {err}")
            continue
        v = res.vertices
        ratio = np.abs(f.h[v]) / np.abs(out.h0[v])
        print(f"{method}: |h|/|h0| at handles {np.round(ratio, 4)}"
              f"  peak |dp|/c {np.nanmax(np.abs(f.dp_rel)):.3g}"
              f"  max |dh_rel| {np.abs(f.dh_rel).max():.3g}")


if __name__ == "__main__":
    main()
