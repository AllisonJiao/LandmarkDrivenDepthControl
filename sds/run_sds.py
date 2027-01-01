"""Optimize a Monster Mash scene with score distillation from Stable Diffusion.

Two parameterizations:
  --param pressure  the pressure change at every vertex (full or spectral)
  --param handles   only the factors of k handles, turned into heights by one
                    of the app's handle methods (handle_model.py)

  python run_sds.py --scene mm_sds_scene.json --prompt "a puffy cloud" --out runs/cloud
  python run_sds.py --scene targets/fish/scene.json --param handles --method P2 \\
      --handles targets/fish/handles_manual.json --radius-px 27 --prompt "a fish" \\
      --out runs/fish/P2_manual_seed0

Handles, the first that applies: --basis (a basis_<method>.json from
landmark_cli --basis, computed once per shape, handle set and method), --handles
(a handle file, scripts/handles.py), --handles-per-sheet k (placed
automatically), else the scene's landmarks (placed in the app before Export for
SDS).

Each step renders --views-per-step random views, lit by a key light from the
camera (tilted at random by up to --light-jitter degrees), and averages their
SDS losses, each with its view's prompt from --prompt-template. Handle runs
report the factors averaged in log space over the last --average-last steps,
with the learning rate decayed to --lr-decay of --lr: the SDS gradient is
mostly noise, so single iterates wander. The logged loss falls mostly because
its timestep range shrinks; run.json's sds_eval compares the start and final
shapes on fixed samples (views, timesteps, noise) instead.

Writes into --out: result.json (load it with "Import SDS result" in the app),
result.obj, render_{front,side,top}.png, progress images, log.csv, theta.npy;
handle runs also factors.json, theta_history.npy and basis/. run.json
(final_task_division.md section 6) is written last, so it marks a finished run.
--render-only writes only the renders of the starting shape.

--config configs/default_handles.json sets the defaults of any options from a
settings file (the configuration every experiment uses; run_experiments.py
passes it); options on the command line still win.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import file_hash, load_config, settings_hash
from handle_model import (METHODS, ROOT, HandleModel, compute_basis, load_basis,
                          place_handles, scene_with_handles)
from pressure import PressureModel
from raster import key_light, look_at, orbit_camera, perspective, render
from scene import Scene

VIEWS = ("front", "side", "back")
# fixed samples for comparing shapes under the diffusion model: 24 views x 3 timesteps
EVAL_VIEWS = [(az, el) for az in range(-150, 181, 30) for el in (0, 20)]
EVAL_T = (0.2, 0.4, 0.6)


def view_name(azimuth, drawing_view="front", facing="right"):
    """The object's view seen from `azimuth` (orbit_camera: 0 looks at the
    drawing, +90 from the canvas's +x side). drawing_view says what the drawing
    itself shows: "front" (a face-on drawing, e.g. a cloud or a teddy-bear
    head) or "side" (a profile, e.g. an animal traced from the side; `facing`
    is where its head points on the canvas)."""
    a = (azimuth + 180) % 360 - 180
    if drawing_view == "front":
        if abs(a) <= 45:
            return "front"
        return "back" if abs(a) >= 135 else "side"
    if abs(a) <= 45 or abs(a) >= 135:
        return "side"
    # the camera at a > 0 sits on the canvas's +x side, facing the end the +x points to
    return "front" if (a > 0) == (facing == "right") else "back"


def sample_view(rng, front_weight):
    elevation = rng.uniform(-10, 45)
    if rng.random() < front_weight:
        azimuth = rng.gauss(0, 50)
    else:
        azimuth = rng.uniform(-180, 180)
    return azimuth, elevation


def jitter_light(light, max_deg, rng):
    """The light direction tilted by up to max_deg degrees towards a random
    direction; rng is the run's random.Random, so runs stay reproducible."""
    if max_deg <= 0:
        return light
    v = torch.tensor([rng.gauss(0, 1) for _ in range(3)], device=light.device)
    w = F.normalize(v - (v @ light) * light, dim=0)
    angle = math.radians(rng.uniform(0, max_deg))
    return math.cos(angle) * light + math.sin(angle) * w


def top_camera(distance, fov_deg=40.0, device="cuda"):
    """Looking down on the sketch (along +y, the image's down) with the back
    sheet at the top of the image: the thickness profile. orbit_camera can't
    make this view, its up vector is parallel to the view direction."""
    eye = torch.tensor([0.0, -distance, 0.0], device=device)
    view = look_at(eye, torch.zeros(3, device=device),
                   torch.tensor([0.0, 0.0, 1.0], device=device))
    return perspective(fov_deg, device=device) @ view, eye


def mesh_vertices(xy, h):
    return torch.cat([xy, h[:, None]], dim=1)


def save_image(path, img):
    arr = img.permute(1, 2, 0).cpu().numpy() if img.dim() == 3 else img.cpu().numpy()
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)


@torch.no_grad()
def save_views(path, xy, h, Fc, distance, res=256):
    tiles = []
    for azimuth in (0, 45, 90, 180):
        mvp, eye = orbit_camera(azimuth, 15, distance)
        img = render(mesh_vertices(xy, h), Fc, mvp, eye, res, res)
        tiles.append(img[0].cpu().numpy())
    grid = np.concatenate(tiles, axis=1)
    Image.fromarray((np.clip(grid, 0, 1) * 255).astype(np.uint8)).save(path)


@torch.no_grad()
def save_renders(out, xy, h, Fc, distance, res=512):
    """render_front/side/top.png: the views the report's figures use."""
    V = mesh_vertices(xy, h)
    cameras = {"front": orbit_camera(0, 0, distance), "side": orbit_camera(90, 0, distance),
               "top": top_camera(distance)}
    for name, (mvp, eye) in cameras.items():
        save_image(os.path.join(out, f"render_{name}.png"), render(V, Fc, mvp, eye, res, res))


@torch.no_grad()
def fixed_sds_loss(guidance, embeddings, xy, Fc, h, args):
    """SDS loss of one shape on fixed samples (views, timesteps, noise), the
    same for every shape: start and final shapes are comparable, unlike the
    logged per-step loss, whose timestep range shrinks over the run. Runs in a
    forked RNG so it doesn't change the optimization's random stream."""
    losses = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for i, (az, el) in enumerate(EVAL_VIEWS):
            mvp, eye = orbit_camera(az, el, args.distance)
            img = render(mesh_vertices(xy, h), Fc, mvp, eye, args.res, args.res,
                         edge_width=args.edge_width)
            for j, t in enumerate(EVAL_T):
                torch.manual_seed(1000 + 10 * i + j)
                view = view_name(az, args.drawing_view, args.facing)
                losses.append(guidance.loss(img, embeddings[view], args.cfg, (t, t)).item())
    return np.array(losses)


def git(*cmd):
    try:
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ""


def shape_name(scene_path):
    """targets/<shape>/scene.json -> <shape>; any other file -> its stem."""
    p = Path(scene_path)
    return p.parent.name if p.stem == "scene" else p.stem


def write_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def handles_from_file(path, scene):
    """Vertices, starting factors and anchor flags of a handle file
    (scripts/handles.py: vertex or position handles, depth units, the mesh
    fingerprint check)."""
    if str(ROOT / "scripts") not in sys.path:
        sys.path.append(str(ROOT / "scripts"))  # appended: sds/ modules win
    from handles import handle_depths, handle_factors, load_handles, resolve_vertices
    hs = load_handles(path)
    vertices = resolve_vertices(scene, hs)
    factors = handle_factors(scene, vertices, handle_depths(hs), hs.depth_unit)
    return vertices, factors, np.array([h.anchor for h in hs.handles], dtype=bool)


def build_handle_model(args, scene, device):
    """The handles and the method's response matrix D from the C++ solver.
    Returns (model, where the handles came from)."""
    if args.handles and args.handles_per_sheet > 0:
        raise SystemExit("give --handles or --handles-per-sheet, not both")
    if args.basis:
        if args.handles_per_sheet > 0:
            raise SystemExit("--basis already fixes the handles; drop --handles-per-sheet")
        basis = load_basis(args.basis)
        if args.method is not None and args.method != basis.method:
            raise SystemExit(f"--method {args.method} but {args.basis} is {basis.method}")
        if args.handles:  # only recorded, but it must be the basis's handle set
            vertices, _, _ = handles_from_file(args.handles, scene)
            if not np.array_equal(vertices, basis.vertices):
                raise SystemExit(f"{args.handles} isn't the handle set of {args.basis}")
        return HandleModel(scene, basis, device=device,
                           shared_scale=args.shared_scale), args.handles

    basis_dir = os.path.join(args.out, "basis")
    os.makedirs(basis_dir, exist_ok=True)
    scene_path = os.path.join(basis_dir, "scene_with_handles.json")
    if args.handles:
        vertices, factors, anchors = handles_from_file(args.handles, scene)
        scene_with_handles(args.scene, vertices, scene_path, factors, anchors)
        source = args.handles
    elif args.handles_per_sheet > 0:
        vertices = place_handles(scene, args.handles_per_sheet, args.seed)
        scene_with_handles(args.scene, vertices, scene_path)
        source = f"auto: {args.handles_per_sheet} per sheet, seed {args.seed}"
    elif scene.landmarks:
        scene_path, source = args.scene, "scene landmarks"
    else:
        raise SystemExit("--param handles: the scene has no landmarks; place handles in "
                         "the app before exporting, or pass --handles or --handles-per-sheet")
    paths = compute_basis(scene_path, (args.method,), args.radius, args.weight, basis_dir,
                          radius_px=args.radius_px)
    return HandleModel(scene, load_basis(paths[args.method][0]), device=device,
                       shared_scale=args.shared_scale), source


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="settings file (configs/default_handles.json): option defaults; "
                         "options on the command line override it")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--shape", default=None,
                    help="name in run.json (default: the scene's folder for "
                         "targets/<shape>/scene.json, else the file name)")
    ap.add_argument("--prompt", default="", help="the object, e.g. 'a fish'")
    ap.add_argument("--prompt-template", default=None,
                    help="per-view prompt with {prompt} (or {obj}) and {view} (front, side, "
                         "back); default '{prompt}, {view} view', for handles "
                         "'a grey clay sculpture of {prompt}, {view} view'")
    ap.add_argument("--negative", default="")
    ap.add_argument("--param", choices=["pressure", "handles"], default="pressure")
    ap.add_argument("--rep", choices=["full", "spectral"], default="full",
                    help="pressure: every vertex, or the first --k eigenmodes")
    ap.add_argument("--k", type=int, default=20, help="spectral modes")
    ap.add_argument("--method", choices=METHODS, default=None,
                    help="handles: the method (default P2, or the --basis file's)")
    ap.add_argument("--basis", default=None,
                    help="handles: a precomputed basis_<method>.json (landmark_cli --basis)")
    ap.add_argument("--handles", default=None, help="handles: a handle file (scripts/handles.py)")
    ap.add_argument("--handles-per-sheet", type=int, default=0,
                    help="handles: place this many per sheet (0: the scene's landmarks)")
    ap.add_argument("--radius", type=float, default=4.0,
                    help="handles: G2/P2 falloff radius in mean edge lengths")
    ap.add_argument("--radius-px", type=float, default=None,
                    help="handles: G2/P2 falloff radius in canvas pixels (replaces --radius)")
    ap.add_argument("--weight", type=float, default=None,
                    help="handles: soft P3 weight (default: hard constraints)")
    ap.add_argument("--iters", type=int, default=None,
                    help="default 1500, for handles 400 (only k parameters)")
    ap.add_argument("--views-per-step", type=int, default=None,
                    help="random views per step, SDS averaged (default 1, for handles 3)")
    ap.add_argument("--light-jitter", type=float, default=0.0,
                    help="tilt the key light by up to this many degrees at random")
    ap.add_argument("--average-last", type=int, default=100,
                    help="handles: report the factors averaged over the last N steps (0: last)")
    ap.add_argument("--shared-scale", action="store_true",
                    help="handles: also optimize one log-factor shared by every free "
                         "handle (overall thickness); the per-handle ones are then "
                         "corrections on top. Same shapes and prior, other coordinates")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--lr-decay", type=float, default=None,
                    help="cosine decay of the learning rate to this fraction of --lr over "
                         "the run (default 1: constant, for handles 0.1)")
    ap.add_argument("--skip-eval", action="store_true",
                    help="skip the fixed-sample SDS loss of the start and final shapes")
    ap.add_argument("--reg", type=float, default=None,
                    help="regularizer weight: pressure 0.5 dp'M dp (default 1e-3), handles "
                         "0.5 mean (log f - log f_start)^2 (default 100)")
    ap.add_argument("--pressure-reg", type=float, default=0.,
                    help="handles only: weight of interior dp' M dp / sum(M), in addition to --reg")
    ap.add_argument("--cfg", type=float, default=100.0)
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--distance", type=float, default=3.2)
    ap.add_argument("--edge-width", type=float, default=1.0,
                    help="half-width in pixels of the renderer's soft silhouette edge; 0 gives "
                         "hard edges, which pass no gradient through the silhouette and "
                         "push shapes fatter (check_renderer.py)")
    ap.add_argument("--front-weight", type=float, default=0.5,
                    help="share of views sampled near azimuth 0 (the drawing's view)")
    ap.add_argument("--drawing-view", choices=["front", "side"], default="front",
                    help="what the drawing shows: the object face-on, or its profile "
                         "(then azimuth 0 is the 'side view' in the prompts)")
    ap.add_argument("--facing", choices=["left", "right"], default="right",
                    help="side drawings: where the object's head points on the canvas")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--render-only", action="store_true",
                    help="only render the starting shape (no diffusion model)")
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    settings = {}
    config_path = pre.parse_known_args()[0].config
    if config_path:
        settings = load_config(config_path)
        allowed = {a.dest for a in ap._actions} - {"help", "config", "scene", "out"}
        unknown = sorted(set(settings) - allowed)
        if unknown:
            raise SystemExit(f"{config_path}: not run_sds.py options here: {unknown}")
        ap.set_defaults(**settings)
    args = ap.parse_args()

    handles = args.param == "handles"
    if not math.isfinite(args.pressure_reg) or args.pressure_reg < 0 or (args.pressure_reg and not handles):
        ap.error("--pressure-reg requires a finite nonnegative weight and handle parameters")
    if args.param == "pressure" and (args.basis or args.handles or args.method):
        raise SystemExit("--basis, --handles and --method need --param handles")
    if handles and args.method is None and not args.basis:
        args.method = "P2"
    if args.reg is None:
        # handles: the SDS gradient on a log-factor at the default inflation
        # averages ~2-10 (std ~30-150) for 8 handles on the ellipse, so 100
        # balances a typical handle near f = 2 (gradient 100 log 2 / 8)
        args.reg = 100.0 if handles else 1e-3
    if args.iters is None:
        args.iters = 400 if handles else 1500
    if args.lr_decay is None:
        # handles: Adam at a constant rate keeps the factors wandering by ~5%
        # (std of log f over the last 100 steps, app egg, 8 handles); decaying
        # to 0.1 of it brings that to ~1%
        args.lr_decay = 0.1 if handles else 1.0
    if args.views_per_step is None:
        args.views_per_step = 3 if handles else 1
    if args.views_per_step < 1:
        raise SystemExit("--views-per-step must be at least 1")
    if args.prompt_template is None:
        args.prompt_template = ("a grey clay sculpture of {prompt}, {view} view" if handles
                                else "{prompt}, {view} view")
    if args.shape is None:
        args.shape = shape_name(args.scene)
    # the settings file's options as this run used them: an option overridden
    # on the command line changes the hash, so run_experiments.py sees the run
    # as made with other settings
    if args.pressure_reg:
        settings["pressure_reg"] = args.pressure_reg
    args.config_sha256 = (settings_hash({k: getattr(args, k) for k in settings})
                          if config_path else None)
    return args


def main():
    args = parse_args()
    started, t0 = time.strftime("%Y-%m-%d %H:%M:%S"), time.perf_counter()
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    with open(args.scene, "rb") as f:
        scene_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda"

    scene = Scene(args.scene)
    handle_source = None
    if args.param == "handles":
        model, handle_source = build_handle_model(args, scene, device)
        args.method = model.method
        what = (f"handles: {args.method}, {len(model.basis.vertices)} handles "
                f"({int(model.basis.anchors.sum())} anchors)")
    else:
        model = PressureModel(scene, rep=args.rep, k=args.k, device=device)
        what = f"pressure: rep={args.rep}"
    if args.pressure_reg:
        model.prepare_pressure(scene)
    model.project_landmarks()
    xy = torch.tensor(scene.V[:, :2], dtype=torch.float32, device=device)
    Fc = torch.tensor(scene.F, dtype=torch.long, device=device)
    shared = getattr(model, "shared", None)
    if args.shared_scale and shared is None:
        raise SystemExit("--shared-scale needs --param handles")
    print(f"{scene.n} vertices, {len(scene.F)} faces, {what}, params={model.theta.numel()}"
          + (" + 1 shared" if shared is not None else ""))

    save_views(os.path.join(args.out, "views_0000.png"), xy, model.heights().detach(),
               Fc, args.distance)
    if args.render_only:
        save_renders(args.out, xy, model.heights().detach(), Fc, args.distance)
        return

    from sds import StableDiffusionSDS
    guidance = StableDiffusionSDS(args.model, device)
    prompts = {v: args.prompt_template.format(prompt=args.prompt, obj=args.prompt, view=v)
               for v in VIEWS}
    embeddings = {v: guidance.encode_text(p, args.negative) for v, p in prompts.items()}
    print("prompts: " + " | ".join(prompts.values()))

    opt = torch.optim.Adam([model.theta] if shared is None else model.free_parameters(),
                           lr=args.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(  # cosine from 1 to lr_decay
        opt, lambda i: args.lr_decay + (1 - args.lr_decay) * 0.5 * (1 + math.cos(math.pi * i / args.iters)))
    eval_start = (None if args.skip_eval else
                  fixed_sds_loss(guidance, embeddings, xy, Fc, model.heights().detach(), args))
    log = open(os.path.join(args.out, "log.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["iter", "t_max", "sds", "reg", "landmark_err", "f_min", "f_max", "ms"]
                    + (["pressure_energy"] if args.pressure_reg else []))
    has_factors = hasattr(model, "factors")
    losses, history, shared_history = [], [], []

    for it in range(1, args.iters + 1):
        start = time.perf_counter()
        t_max = 0.98 - (0.98 - 0.5) * it / args.iters
        opt.zero_grad()
        sds_mean = 0.0
        # one backward per view: each view's graph (render, VAE encoder) is
        # freed before the next, so memory doesn't grow with the view count
        for _ in range(args.views_per_step):
            azimuth, elevation = sample_view(rng, args.front_weight)
            mvp, eye = orbit_camera(azimuth, elevation, args.distance)
            light = jitter_light(key_light(eye), args.light_jitter, rng)
            img = render(mesh_vertices(xy, model.heights()), Fc, mvp, eye, args.res, args.res,
                         light_dir=light, edge_width=args.edge_width)
            view = view_name(azimuth, args.drawing_view, args.facing)
            sds = guidance.loss(img, embeddings[view], args.cfg, (0.02, t_max))
            (sds / args.views_per_step).backward()
            sds_mean += sds.item() / args.views_per_step
        reg = model.regularizer()
        penalty = args.reg * reg
        if args.pressure_reg:
            pressure_energy = model.pressure_energy()
            penalty = penalty + args.pressure_reg * pressure_energy
        penalty.backward()
        opt.step()
        schedule.step()
        model.project_landmarks()
        losses.append(sds_mean)
        if has_factors:  # the handles' whole log-factors, shared part included
            history.append(model.log_factors().detach().cpu().numpy().copy())
            if shared is not None:
                shared_history.append(float(shared))

        ms = (time.perf_counter() - start) * 1000
        f_min = f_max = ""
        if has_factors:
            f = model.factors().detach()
            f_min, f_max = f"{f.min().item():.4f}", f"{f.max().item():.4f}"
        writer.writerow([it, f"{t_max:.3f}", f"{sds_mean:.4f}", f"{reg.item():.6f}",
                         f"{model.landmark_error():.2e}", f_min, f_max, f"{ms:.1f}"]
                        + ([pressure_energy.item()] if args.pressure_reg else []))
        if it % 100 == 0 or it == args.iters:
            log.flush()
            save_views(os.path.join(args.out, f"views_{it:04d}.png"), xy,
                       model.heights().detach(), Fc, args.distance)
            print(f"iter {it}: sds {sds_mean:.2f}, reg {reg.item():.4f}, {ms:.0f} ms/it")
    log.close()

    factors = factors_last = spread = shared_final = None
    n_avg = 0
    if has_factors:
        factors_last = model.factors().detach().cpu().numpy().tolist()
        np.save(os.path.join(args.out, "theta_history.npy"), np.array(history))
        n_avg = min(args.average_last, len(history))
        if n_avg > 0 and model.theta.numel() > 0:
            last = np.array(history[-n_avg:])
            # spread: the largest std of a log-factor over the averaged steps
            # (0.05 = factors still moving by about 5%)
            spread = float(last.std(axis=0).max())
            model.set_log_factors(last.mean(axis=0))
        else:
            model.set_log_factors(model.log_factors().detach())
        if shared is not None and shared_history:  # how much of the change it carried
            np.save(os.path.join(args.out, "shared_history.npy"), np.array(shared_history))
            shared_final = float(np.mean(shared_history[-n_avg:] if n_avg > 0
                                         else shared_history[-1:]))
        factors = model.factors().detach().cpu().numpy().tolist()

    h = model.heights().detach()
    sds_eval = None
    if eval_start is not None:
        eval_final = fixed_sds_loss(guidance, embeddings, xy, Fc, h, args)
        sds_eval = {"samples": len(eval_start), "start": float(eval_start.mean()),
                    "final": float(eval_final.mean()),
                    "change": float(eval_final.mean() / eval_start.mean() - 1),
                    "lower_frac": float((eval_final < eval_start).mean())}
    scene.write_result(os.path.join(args.out, "result.json"), h.cpu().numpy())
    scene.write_obj(os.path.join(args.out, "result.obj"), h.cpu().numpy())
    save_renders(args.out, xy, h, Fc, args.distance)
    np.save(os.path.join(args.out, "theta.npy"), model.theta.detach().cpu().numpy())
    if has_factors:
        # the handles with their final factors: the same edit in the app is
        # these landmarks under the same method, radius and weight
        with open(os.path.join(args.out, "factors.json"), "w") as fh:
            json.dump({"method": args.method, "radius": model.basis.radius,
                       "radius_px": model.basis.radius_px, "weight": args.weight,
                       "landmarks": model.factor_table()}, fh, indent=1)

    basis = model.basis if has_factors else None
    write_json_atomic(os.path.join(args.out, "run.json"), {
        # final_task_division.md section 6
        "shape": args.shape, "prompt": args.prompt, "method": basis and basis.method,
        "handle_file": handle_source, "k": basis and len(basis.vertices), "seed": args.seed,
        "iters": args.iters, "lr": args.lr, "cfg": args.cfg,
        "views_per_step": args.views_per_step, "git_commit": commit,
        "factors": factors, "loss": losses, "sds_eval": sds_eval,
        # more of the setup and the result
        "prompt_template": args.prompt_template, "prompts": prompts, "reg": args.reg,
        "pressure_reg": args.pressure_reg,
        "lr_decay": args.lr_decay,
        "light_jitter": args.light_jitter, "basis_file": args.basis,
        "basis_sha256": file_hash(args.basis) if args.basis else None,
        "config": args.config, "config_sha256": args.config_sha256,
        "radius_edges": basis and basis.radius, "radius_px": basis and basis.radius_px,
        "weight": basis and basis.weight,
        "handles": basis and basis.vertices.tolist(),
        "anchors": basis and basis.anchors.tolist(),
        "average_last": n_avg, "factors_last": factors_last, "factor_spread": spread,
        "shared_scale": bool(args.shared_scale), "shared_log_factor": shared_final,
        "scene": args.scene, "scene_sha256": scene_hash, "git_dirty": dirty,
        "started": started, "seconds": round(time.perf_counter() - t0, 1),
        "args": vars(args)})
    if factors is not None:
        print("factors " + " ".join(f"{f:.3f}" for f in factors)
              + (f"  (mean of the last {n_avg} steps, spread {spread:.3f})" if spread else ""))
    if sds_eval:
        print(f"fixed-sample SDS loss: start {sds_eval['start']:.0f} -> final "
              f"{sds_eval['final']:.0f} ({100 * sds_eval['change']:+.1f}%), lower on "
              f"{100 * sds_eval['lower_frac']:.0f}% of {sds_eval['samples']} samples")
    print(f"wrote {args.out}/run.json")


if __name__ == "__main__":
    main()
