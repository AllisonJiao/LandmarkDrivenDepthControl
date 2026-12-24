"""Runs the SDS experiment matrix (final_task_division.md section 9, task A6):
shapes x handle sets x methods x seeds, one run_sds.py process per run.

  python run_experiments.py --dry-run
  python run_experiments.py --shapes fish --sets manual --methods P2
  python run_experiments.py --rerun-stale
  python run_experiments.py --runs-dir sds/runs/smoke --set iters=20 --limit 2

Every shape and handle set gets the bases of all methods from one
landmark_cli --basis call, kept in <runs>/<shape>/basis/<set>/ and reused until
its inputs change (scene, handles, radius, weight, CLI build). Each run gets
its --basis, so the C++ solver never runs inside the SDS loop.

A run lives in <runs>/<shape>/<method>_<set>_seed<s>/ and is
  done     run.json exists, made with the current basis and settings
  stale    run.json exists, made with another basis or other settings;
           skipped unless --rerun-stale
  todo     no run.json yet (never run, failed or interrupted)
  blocked  an input is missing or invalid (scene, prompt, handle file)
Runs start seed by seed (every run of seed 0 first), so partial results cover
all shapes and methods. A failed run's log is run_sds.log in its folder; the
failure is added to <runs>/failures.jsonl, and the run is tried again next
time.

Experiment file (configs/experiments.json; paths relative to the repository):
  run_config   run_sds.py settings for every run (configs/default_handles.json);
               --set key=value overrides one for this invocation
  runs_dir, targets_dir
  basis_dir    where the bases go, default "{runs}/{shape}/basis/{set}";
               "targets/{shape}/basis/{set}" is where sds/evaluate.py reads them
  methods, seeds
  handle_sets  {set: a handle file in the shape's folder, or {"per_sheet": k}:
               k handles per sheet by farthest-point sampling, written to
               <runs>/<shape>/handles/<set>.json}
  prompts      {shape: the object in the prompt template, e.g. "a fish"}
  shape_settings  {shape: run settings of that shape only, e.g.
               {"drawing_view": "side", "facing": "right"} for an animal
               traced from the side}
  shapes       [] for every <targets_dir>/<shape>/scene.json; or a list of
               names, or of {"name", "scene", "prompt", "handle_sets",
               "settings"} (these handle files are paths from the repository
               root)
Each shape's runs get one settings file, <runs>/settings/<shape>_<hash>.json:
the run_config's settings, the shape's own and its prompt, then --set.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from config import file_hash, load_config, settings_hash
from handle_model import CLI, METHODS, ROOT, compute_basis, place_handles, scene_with_handles
from scene import Scene

SDS = Path(__file__).resolve().parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.append(str(ROOT / "scripts"))  # appended: sds/ modules win
from handles import (Handle, HandleSet, handle_depths, handle_factors,  # noqa: E402
                     load_handles, mesh_fingerprint, resolve_vertices, save_handles)

SECONDS_PER_RUN = 100.0  # until runs have finished: 400 steps x 3 views, RTX GPU


def repo_path(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def rel(p):
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def write_json_atomic(path, data):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cli_id():
    """Identifies the solver build: a rebuilt CLI invalidates cached bases."""
    files = [CLI, CLI.with_suffix(".wasm")]
    return "+".join(file_hash(f) if f.exists() else "missing" for f in files)


# --- the plan ---------------------------------------------------------------

@dataclass
class Shape:
    name: str
    scene: Path
    prompt: str = None
    handle_sets: dict = field(default_factory=dict)  # set -> {"file": Path} or {"per_sheet": k}
    settings: dict = field(default_factory=dict)  # run settings of this shape only
    config_id: str = None  # hash of every setting its runs get, the prompt included


@dataclass
class Group:
    """A shape and a handle set: the runs that share one basis per method."""
    shape: Shape
    set: str
    basis_dir: Path
    problem: str = None
    scene: Scene = None
    handle_file: Path = None
    generated: bool = False  # handle_file is written from vertices (per_sheet)
    vertices: np.ndarray = None
    factors: np.ndarray = None
    anchors: np.ndarray = None
    inputs: dict = None
    basis_settings: dict = None  # radius, radius_px, weight

    def basis_path(self, method):
        return self.basis_dir / f"basis_{method}.json"

    def basis_ready(self, method):
        """The cached basis of `method` was made from this group's inputs."""
        try:
            return (read_json(self.basis_dir / "inputs.json") == self.inputs
                    and self.basis_path(method).exists())
        except (OSError, ValueError):
            return False


@dataclass
class Run:
    group: Group
    method: str
    seed: int
    out: Path
    status: str = "todo"
    note: str = ""
    seconds: float = None

    @property
    def name(self):
        return f"{self.group.shape.name}/{self.out.name}"


def load_shapes(exp):
    targets = repo_path(exp.get("targets_dir", "sds/targets"))
    entries = exp.get("shapes") or sorted(p.parent.name for p in targets.glob("*/scene.json"))
    shapes = []
    for e in entries:
        e = {"name": e} if isinstance(e, str) else dict(e)
        folder = targets / e["name"]
        sets = {s: spec if isinstance(spec, dict) else {"file": folder / spec}
                for s, spec in exp["handle_sets"].items()}
        sets.update({s: spec if isinstance(spec, dict) else {"file": repo_path(spec)}
                     for s, spec in e.get("handle_sets", {}).items()})
        scene = repo_path(e["scene"]) if "scene" in e else folder / "scene.json"
        prompt = e.get("prompt", exp.get("prompts", {}).get(e["name"]))
        own = {**exp.get("shape_settings", {}).get(e["name"], {}), **e.get("settings", {})}
        shapes.append(Shape(e["name"], scene, prompt, sets,
                            {k.replace("-", "_"): v for k, v in own.items()}))
    return shapes


def resolve_group(shape, set_name, spec, runs, basis_dir, basis_settings, cli, scenes):
    g = Group(shape, set_name, repo_path(basis_dir.format(runs=runs, shape=shape.name,
                                                          set=set_name)))
    if not shape.scene.exists():
        g.problem = f"no scene {rel(shape.scene)}"
        return g
    if not shape.prompt:
        g.problem = f"no prompt for {shape.name} in the experiment file's prompts"
        return g
    if shape.scene not in scenes:
        scenes[shape.scene] = Scene(str(shape.scene))
    g.scene = scenes[shape.scene]
    try:
        if "per_sheet" in spec:
            g.vertices = place_handles(g.scene, int(spec["per_sheet"]))
            g.factors = np.ones(len(g.vertices))
            g.anchors = np.zeros(len(g.vertices), dtype=bool)
            g.handle_file = runs / shape.name / "handles" / f"{set_name}.json"
            g.generated = True
        elif "file" in spec:
            g.handle_file = Path(spec["file"])
            if not g.handle_file.exists():
                g.problem = f"no handle file {rel(g.handle_file)}"
                return g
            hs = load_handles(str(g.handle_file))
            g.vertices = resolve_vertices(g.scene, hs)
            g.factors = handle_factors(g.scene, g.vertices, handle_depths(hs), hs.depth_unit)
            g.anchors = np.array([h.anchor for h in hs.handles], dtype=bool)
        else:
            g.problem = f'handle set {set_name}: give a file name or {{"per_sheet": k}}'
            return g
    except (ValueError, KeyError) as e:
        g.problem = f"handle set {set_name}: {e}"
        return g
    g.inputs = {"scene_sha256": file_hash(shape.scene), "handles": g.vertices.tolist(),
                "factors": g.factors.tolist(), "anchors": g.anchors.tolist(),
                **basis_settings, "cli": cli}
    return g


def run_status(run):
    """(status, note) of a run from its run.json (see the module docstring)."""
    g = run.group
    config_id = g.shape.config_id
    record = run.out / "run.json"
    if not record.exists():
        return ("blocked", g.problem) if g.problem else ("todo", "")
    try:
        r = read_json(record)
    except (OSError, ValueError) as e:
        return "todo", f"unreadable run.json: {e}"
    run.seconds = r.get("seconds")
    if g.problem:
        return "done", f"not checked: {g.problem}"
    if not g.basis_ready(run.method):
        return "done", "its basis is to be recomputed; checked then"
    other = [what for what, same in
             (("settings", r.get("config_sha256") == config_id),
              ("basis", r.get("basis_sha256") == file_hash(g.basis_path(run.method))))
             if not same]
    return ("stale", "made with other " + " and ".join(other)) if other else ("done", "")


def print_plan(groups, runs):
    for g in groups:
        mine = [r for r in runs if r.group is g]
        if not mine:
            continue
        what = (f"{len(g.vertices)} handles, {rel(g.handle_file)}"
                + (" (placed per sheet)" if g.generated else "")) if g.problem is None \
            else f"BLOCKED: {g.problem}"
        print(f"{g.shape.name} / {g.set}: {what}")
        for r in mine:
            note = r.note if r.note and r.note != g.problem else ""
            print(f"  {r.status:<8} {r.out.name}" + (f"  ({note})" if note else ""))


def eta(runs, n):
    done = [r.seconds for r in runs if r.seconds]
    # median: one run that spanned a sleeping PC shouldn't move the estimate
    per = float(np.median(done)) if done else SECONDS_PER_RUN
    return f"~{n * per / 60:.0f} min ({per:.0f} s per run" + \
        (", measured)" if done else ", a guess until runs finish)")


def summary(runs, will_start):
    counts = {s: sum(r.status == s for r in runs) for s in ("done", "stale", "todo", "blocked")}
    line = f"{len(runs)} runs: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n)
    if will_start:
        line += f"; {len(will_start)} to run, {eta(runs, len(will_start))}"
    print(line)


# --- running ----------------------------------------------------------------

def prepare_group(g, methods, basis_settings):
    """Writes a placed handle set and computes the bases if not cached."""
    if g.generated:
        hs = HandleSet(handles=[Handle(vertex=int(v), depth=1.0) for v in g.vertices],
                       depth_unit="factor", mesh=mesh_fingerprint(g.scene))
        g.handle_file.parent.mkdir(parents=True, exist_ok=True)
        save_handles(hs, str(g.handle_file))
    if all(g.basis_ready(m) for m in methods):
        return
    g.basis_dir.mkdir(parents=True, exist_ok=True)
    (g.basis_dir / "inputs.json").unlink(missing_ok=True)  # invalid until rewritten
    scene_path = scene_with_handles(str(g.shape.scene), g.vertices,
                                    str(g.basis_dir / "scene_with_handles.json"),
                                    g.factors, g.anchors)
    t0 = time.perf_counter()
    compute_basis(scene_path, tuple(methods), basis_settings["radius"],
                  basis_settings["weight"], g.basis_dir, radius_px=basis_settings["radius_px"])
    write_json_atomic(g.basis_dir / "inputs.json", g.inputs)
    print(f"basis {g.shape.name} / {g.set}: {', '.join(methods)} "
          f"({time.perf_counter() - t0:.1f} s)")


def log_failure(path, run, error, log=None):
    tail = []
    if log is not None and log.exists():
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "run": rel(run.out),
             "shape": run.group.shape.name, "set": run.group.set, "method": run.method,
             "seed": run.seed, "error": error, "log": log and rel(log), "tail": tail}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def launch(run, settings_file, timeout, online=False):
    """Runs run_sds.py with its shape's settings file (which holds the prompt);
    returns None on success, else what went wrong."""
    g = run.group
    run.out.mkdir(parents=True, exist_ok=True)
    if (run.out / "run.json").exists():  # a stale run being redone: keep its record
        os.replace(run.out / "run.json", run.out / "run.stale.json")
    cmd = [sys.executable, rel(SDS / "run_sds.py"), "--config", rel(settings_file),
           "--param", "handles", "--scene", rel(g.shape.scene), "--shape", g.shape.name,
           "--method", run.method,
           "--basis", rel(g.basis_path(run.method)), "--handles", rel(g.handle_file),
           "--seed", str(run.seed), "--out", rel(run.out)]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    if not online:  # the model is cached: no Hugging Face check that can drop a run
        env["HF_HUB_OFFLINE"] = "1"
    log = run.out / "run_sds.log"
    with open(log, "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n\n")
        f.flush()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"timed out after {timeout:.0f} s"
    if proc.returncode != 0:
        return f"exit code {proc.returncode}"
    if not (run.out / "run.json").exists():
        return "finished without run.json"
    return None


def parse_set(items):
    """--set key=value (value as JSON if it parses, else a string)."""
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set {item}: expected key=value")
        try:
            out[key.replace("-", "_")] = json.loads(value)
        except ValueError:
            out[key.replace("-", "_")] = value
    return out


def pick(available, wanted, what):
    if not wanted:
        return list(available)
    chosen = [type(available[0])(w) if available else w for w in wanted.split(",")]
    unknown = [c for c in chosen if c not in available]
    if unknown:
        raise SystemExit(f"unknown {what} {unknown}; the experiment file has {list(available)}")
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(SDS / "configs" / "experiments.json"),
                    help="experiment file (default configs/experiments.json)")
    ap.add_argument("--runs-dir", default=None, help="instead of the file's runs_dir")
    ap.add_argument("--shapes", help="comma list: only these shapes")
    ap.add_argument("--sets", help="comma list: only these handle sets")
    ap.add_argument("--methods", help="comma list: only these methods")
    ap.add_argument("--seeds", help="comma list: only these seeds")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a run setting (runs made so become stale for the file's)")
    ap.add_argument("--dry-run", action="store_true", help="list the runs; run nothing")
    ap.add_argument("--rerun-stale", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="start at most this many runs")
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per run")
    ap.add_argument("--online", action="store_true",
                    help="let runs reach Hugging Face (only to download the model the "
                         "first time; by default runs use the cached copy offline)")
    args = ap.parse_args()

    exp = read_json(args.config)
    file_settings, overrides = load_config(repo_path(exp["run_config"])), parse_set(args.set)
    runs_dir = repo_path(args.runs_dir or exp.get("runs_dir", "sds/runs"))
    basis_dir = exp.get("basis_dir", "{runs}/{shape}/basis/{set}")
    bad = [m for m in exp["methods"] if m not in METHODS]
    if bad:
        raise SystemExit(f"{args.config}: unknown methods {bad}")
    methods = pick(exp["methods"], args.methods, "methods")
    seeds = pick(exp["seeds"], args.seeds, "seeds")

    shapes = load_shapes(exp)
    if not shapes:
        print(f"no shapes: add {rel(repo_path(exp.get('targets_dir', 'sds/targets')))}"
              "/<shape>/scene.json (B3) or list shapes in the experiment file")
        return 0
    shapes = [s for s in shapes if s.name in pick([s.name for s in shapes], args.shapes, "shapes")]

    # every setting a shape's runs get: the file's, the shape's own (its prompt
    # too), then --set; its hash tells which finished runs are stale
    full_settings = {}
    for shape in shapes:
        prompt = {"prompt": shape.prompt} if shape.prompt else {}
        full_settings[shape.name] = {**file_settings, **shape.settings, **prompt, **overrides}
        shape.config_id = settings_hash(full_settings[shape.name])

    cli, scenes, groups, runs = cli_id(), {}, [], []
    for shape in shapes:
        s = full_settings[shape.name]
        basis_settings = {"radius": s.get("radius", 4.0), "radius_px": s.get("radius_px"),
                          "weight": s.get("weight")}
        sets = pick(list(shape.handle_sets), args.sets, "handle sets") if args.sets else \
            list(shape.handle_sets)
        for set_name in sets:
            g = resolve_group(shape, set_name, shape.handle_sets[set_name], runs_dir,
                              basis_dir, basis_settings, cli, scenes)
            g.basis_settings = basis_settings
            groups.append(g)
            for method in methods:
                for seed in seeds:
                    r = Run(g, method, seed, runs_dir / shape.name / f"{method}_{set_name}_seed{seed}")
                    r.status, r.note = run_status(r)
                    runs.append(r)

    def to_start():
        todo = [r for r in runs if r.status == "todo"
                or (args.rerun_stale and r.status == "stale")]
        todo.sort(key=lambda r: seeds.index(r.seed))  # stable: shape, set, method within a seed
        return todo[:args.limit] if args.limit is not None else todo

    print_plan(groups, runs)
    summary(runs, to_start())
    if args.dry_run:
        return 0

    # each shape's effective settings, as the file its runs get (run.json names it)
    settings_files = {}
    for shape in shapes:
        path = runs_dir / "settings" / f"{shape.name}_{shape.config_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, {"_from": rel(repo_path(exp["run_config"])),
                                 "_shape": shape.settings, "_overrides": overrides,
                                 **full_settings[shape.name]})
        settings_files[shape.name] = path
    failures = runs_dir / "failures.jsonl"

    # every basis first (a second or less each): solver problems show up before
    # the GPU work, and finished runs get checked against the current bases
    failed, first = 0, to_start()
    for g in groups:
        if g.problem:
            continue
        try:
            prepare_group(g, exp["methods"], g.basis_settings)
        except Exception as e:  # noqa: BLE001 - logged, then the group's runs are skipped
            g.problem = f"basis failed: {str(e).strip().splitlines()[0]}"
            for r in first:
                if r.group is g:
                    log_failure(failures, r, g.problem)
                    failed += 1
            print(f"basis {g.shape.name} / {g.set}: FAILED ({g.problem})")
    stale_before = sum(r.status == "stale" for r in runs)
    for r in runs:
        r.status, r.note = run_status(r)
    if sum(r.status == "stale" for r in runs) > stale_before:
        print("with the current bases:")
        print_plan(groups, runs)
        summary(runs, to_start())

    queue = to_start()
    if not queue:
        print("nothing to run")
        return 1 if failed else 0
    print(f"running {len(queue)}, {eta(runs, len(queue))}; settings in "
          f"{rel(runs_dir / 'settings')}")
    for i, r in enumerate(queue, 1):
        print(f"[{i}/{len(queue)}] {r.name} ...", end=" ", flush=True)
        t0 = time.perf_counter()
        try:
            error = launch(r, settings_files[r.group.shape.name], args.timeout, args.online)
        except KeyboardInterrupt:
            print(f"\ninterrupted: {r.name} has no run.json and runs again next time")
            return 130
        if error:
            failed += 1
            log_failure(failures, r, error, r.out / "run_sds.log")
            r.status = "todo"
            print(f"FAILED ({error}; log {rel(r.out / 'run_sds.log')})")
            continue
        r.status, r.note, r.seconds = "done", "", time.perf_counter() - t0
        ev = read_json(r.out / "run.json").get("sds_eval")
        print(f"ok, {r.seconds:.0f} s" + (f", fixed-sample SDS loss {100 * ev['change']:+.1f}%"
                                         if ev else "")
              + (f"; {eta(runs, len(queue) - i)} left" if i < len(queue) else ""))
    summary(runs, [])
    if failed:
        print(f"{failed} failed: see {rel(failures)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
