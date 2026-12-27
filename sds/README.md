# Score distillation in pressure space

Optimizes the inflation pressure of a Monster Mash sketch so that renders of the
inflated shape match a text prompt (DreamFusion-style score distillation with
Stable Diffusion). The shape stays an inflation of the drawing: x, y are fixed,
the outline stays clamped, and only the pressure changes, so the result can
still be edited with landmarks in the app.

## Setup (Windows, RTX 50 series)

```bash
python -m venv ../../tools/sdsenv
../../tools/sdsenv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
../../tools/sdsenv/Scripts/python -m pip install -r requirements.txt
```

Stable Diffusion weights (about 4 GB) download to the Hugging Face cache on the first run.

## Use

1. In the app: draw, Inflate, optionally place landmarks, then **Export for SDS…** (`mm_sds_scene.json`).
2. Run:
   ```bash
   ../../tools/sdsenv/Scripts/python run_sds.py --scene mm_sds_scene.json --prompt "a puffy cloud" --out runs/cloud
   ```
   `--rep spectral --k 20` restricts the pressure change to the first 20 Laplacian eigenmodes.

   **Handles only:** `--param handles --method P2` optimizes only the handle factors, through one
   of the app's handle methods (G1, G2, P1, P2, P3, with `--radius` and `--weight` as in the app,
   or `--radius-px` for the G2/P2 radius in canvas pixels). The handles are, the first that
   applies: `--basis basis_P2.json` (D computed in advance by `landmark_cli --basis`),
   `--handles <file>` (a handle file, `scripts/handles.py`), `--handles-per-sheet k` (placed
   automatically), or the scene's landmarks. Computing D needs the command-line tool
   (`./build-web.sh`), and `MM_NODE` if Node can't be found.
   ```bash
   ../../tools/sdsenv/Scripts/python run_sds.py --scene targets/fish/scene.json --param handles \
       --handles targets/fish/handles_manual.json --radius-px 27 --prompt "a fish" --out runs/fish/P2_manual_seed0
   ```
   Defaults for handles: 400 steps, 3 random views per step (SDS averaged), prompts
   `--prompt-template "a grey clay sculpture of {prompt}, {view} view"` with `{view}` front,
   side or back, regularizer `0.5 mean (log f - log f_start)^2` with `--reg 100`.
   `--light-jitter 15` tilts the key light at random (off by default). Because the SDS
   gradient is mostly noise, the learning rate decays (cosine) to `--lr-decay 0.1` of `--lr`,
   and the reported factors are averaged in log space over the last `--average-last 100`
   steps. The logged loss falls mostly because its timestep range shrinks, so it says little
   about the shape; `sds_eval` in `run.json` compares the start and final shapes on 72 fixed
   samples (views, timesteps, noise) instead (`--skip-eval` to skip). `run.json` follows
   `final_task_division.md` §6 (factors, loss, settings, plus `factor_spread`, the largest
   std of a log-factor over the averaged steps); it is written last, so it marks a finished
   run. The run also writes `factors.json` (the handles
   with their final factors), `theta_history.npy` and `render_{front,side,top}.png`.
   `check_basis.py --scene <file>` checks the method matrices against the app's solver.
   `--config configs/default_handles.json` takes every setting from the experiments' settings
   file (options on the command line still win); `run.json` then records its hash.
3. In the app: **Import SDS result…** with `runs/cloud/result.json`, then keep editing with landmarks.

Without the app, `make_test_scene.py` writes a synthetic inflated ellipse in the same format, and
`check.py --scene <file>` verifies the forward model, the silhouette and the renderer's gradients;
`check_renderer.py --shape <name>` tests the gradient through the silhouette (below).

## Renderer: gradient through the silhouette

`raster.py` blends the pixels next to the silhouette between the surface and the
background by their distance to the nearest silhouette edge of the mesh (`--edge-width`,
the ramp's half-width, default 1 px). The distance follows the vertices, so the image has
a gradient through the silhouette.

With hard edges (`--edge-width 0`, the renderer until 2026-12-26) it has none, and in
every view but the drawing's an image loss pushes the shape fatter: a covered pixel that
should be background can change only through its shading, and inflating brightens it.

`check_renderer.py --shape <name>` is the test, without Stable Diffusion. Renders of a
shape the handles reach exactly stand in for the diffusion model. It checks that the
gradient matches a finite difference in four views, and that the run's optimizer and
views recover the target's heights (400 steps, every pixel in the loss).

P3, 8 handles per sheet, the oracle shape as the target:

| | cos(autograd, finite difference) from the end / from above | height gap to the target after the fit |
|---|---|---|
| killer whale, hard edges | −0.40 / −0.88 | 9.43 → 160.76 px (volume 5.19× the target's) |
| killer whale, soft edges | +1.00 / +1.00 | 9.43 → 0.46 px |
| Blub, hard edges | +0.36 / −0.87 | 13.88 → 136.93 px (4.47×) |
| Blub, soft edges | +1.00 / +1.00 | 13.88 → 0.69 px |
| lime, hard edges | +0.96 / +0.96 | 27.86 → 165.14 px (2.38×) |
| lime, soft edges | +1.00 / +1.00 | 27.86 → 0.00 px |

The avocado and the kiwi pass too, with random target factors (0.00 px each), and so
does Blub with P2 (1.45 px). A render takes 8 ms with soft edges and 6 ms without.

SDS before and after, same settings and seeds (8 handles per sheet, 2 seeds; depth error
in px, gap closed in brackets):

| | default | SDS, hard edges | SDS, soft edges | oracle |
|---|---|---|---|---|
| killer whale, P2 | 16.21 | 16.63 (−0.08), 18.43 (−0.44) | 15.59 (+0.12), 16.37 (−0.03) | 11.16 |
| killer whale, P3 | 16.21 | 16.30 (−0.01), 20.35 (−0.65) | 14.71 (+0.24), 16.66 (−0.07) | 9.85 |
| avocado, P2 | 20.71 | 16.27 (+0.34), 20.36 (+0.03) | 17.46 (+0.25), 15.42 (+0.40) | 7.47 |
| avocado, P3 | 20.71 | 21.02 (−0.02), 23.73 (−0.18) | 9.40 (+0.69), 9.40 (+0.69) | 4.22 |
| Blub, P2 | 24.12 | 31.63 (−1.40), 31.56 (−1.38) | 22.01 (+0.39), 24.17 (−0.01) | 18.74 |
| Blub, P3 | 24.12 | 56.04 (−2.72), 40.07 (−1.36) | 20.17 (+0.34), 20.95 (+0.27) | 12.39 |
| kiwi, P2 | 26.69 | 24.95 (+0.10), 20.87 (+0.34) | 29.03 (−0.14), 24.11 (+0.15) | 9.48 |
| kiwi, P3 | 26.69 | 29.01 (−0.11), 25.26 (+0.07) | 20.41 (+0.29), 25.82 (+0.04) | 4.96 |
| lime, P2 | 34.33 | 17.61 (+0.71), 22.62 (+0.50) | 25.64 (+0.37), 31.57 (+0.12) | 10.69 |
| lime, P3 | 34.33 | 19.66 (+0.52), 24.70 (+0.34) | 22.58 (+0.42), 25.73 (+0.31) | 6.16 |

- **Soft edges:** 16 of 20 runs beat the default; the mean gap closed is +0.16 for P2 and
  +0.32 for P3 (7 and 9 of 10 runs better than the default).
- **Hard edges:** 9 of 20, with means of −0.13 and −0.41. 16 of those runs made the shape
  fatter, which helped the three fruit (their default is too thin) and hurt the whale and Blub.
- **Volume:** it moved towards the real shape's in 15 of 20 runs with soft edges (12 with hard).
- **Still short of the plan's go/no-go** on the killer whale with P2 (0.2 on both seeds).
- The soft-edge runs are in `runs/soft_edges/` and were made from an uncommitted tree.

- **Left hard:** contours inside the image, where one part of the surface is in front
  of another. Only the outline of the coverage is blended.
- **Earlier runs are stale.** `configs/default_handles.json` now sets `edge_width`, so
  `run_experiments.py` lists runs made with hard edges as made with other settings.

## Handle count, and the shared factor

P3 with soft edges and the default settings, 2 seeds per shape. Mean depth error in px, with
the mean gap closed in brackets (each count against its own oracle):

| Handles per sheet | 4 | 8 | 16 | 16 with `--shared-scale` |
|---|---|---|---|---|
| avocado, kiwi, lime | 13.0 (+0.72) | 18.9 (+0.41) | 23.3 (+0.21) | 22.3 (+0.26) |
| killer whale, Blub | 19.3 (+0.16) | 18.1 (+0.20) | 17.5 (+0.19) | not run |
| oracle, all five shapes | 9.8 | 7.5 | 5.2 | 5.2 |

- **More handles hurt SDS on the fruit** and make little difference on the whale and Blub,
  while the oracle keeps improving. With more handles the overall thickness moves less: the
  mean log-factor peaks at +0.08 to +0.18 with 4 per sheet and at +0.02 to +0.10 with 16.
- **`run_sds.py --shared-scale`** (off by default) adds one log-factor `g` shared by every
  free handle, so a handle's factor is `exp(theta_k + g)`. The prior stays on `theta_k + g`:
  the shapes and the loss are the same functions of the factors, only the coordinates change.
  `dL/dg` is the sum of the handles' gradients. At the end `g` is folded into the factors, so
  `factors.json` and `theta.npy` are as before; `run.json` adds `shared_log_factor`, and
  `shared_history.npy` has `g` per step.
- **What it changed:** with 16 per sheet the mean log-factor now peaks at +0.13 to +0.28, as
  far as with 4 per sheet. It doesn't stay: by the last step it is back within 0.03 of zero in
  3 of the 6 runs (both lime runs and one kiwi run) and at +0.05 to +0.10 in the others. The
  4-per-sheet runs end at +0.06 to +0.17.
- **Result:** 22.3 px against 23.3 px without it, so it is not a fix for the handle count.
  The two avocado seeds agree better with it (11.99 and 11.61 px, against 14.51 and 9.24).
- **Not tested:** why the overall thickness comes back. The noise level's upper bound falls
  from 0.98 to 0.5 over a run and the learning rate to a tenth, so the push towards a fatter
  shape may come mostly from the early steps.
- Runs and scores: `runs/soft_edges/<shape>/sds_p3_handles.csv` and
  `runs/shared_scale/<shape>/sds_p3_k16_shared.csv`, made from an uncommitted tree.

## Experiments

`run_experiments.py` runs the matrix of `final_task_division.md` §9 from
`configs/experiments.json`: every shape (`targets/<shape>/scene.json` at the repository root,
with its prompt in the file's `prompts`) × handle set (`targets/<shape>/handles/fps_k8.json`
etc., from B4) × method × seed, each run with the settings of `configs/default_handles.json`
(A5 freezes them there) plus the shape's own `shape_settings`. The G2/P2 radius is 4 mean edge
lengths, as in `evaluate.py`; the bases go to `targets/<shape>/basis/<set>/`, where
`evaluate.py` reads them, so SDS and the oracle use the same D. Then
`python sds/evaluate.py evaluate --shape killer_whale --handles fps_k8 --runs sds/runs/killer_whale`
(newton-env: needs `trimesh` and the depth maps from `python sds/targets.py killer_whale`).

**Side drawings.** An animal traced from the side has its profile at azimuth 0: set
`"drawing_view": "side"` and `"facing": "left"|"right"` (where its head points on the canvas)
in `shape_settings`, and the prompts say "side view" for the drawing's view and "front"/"back"
for the head and tail ends (`run_sds.py --drawing-view side --facing right`).
```bash
../../tools/sdsenv/Scripts/python run_experiments.py --dry-run      # list every run and its status
../../tools/sdsenv/Scripts/python run_experiments.py                # run what isn't done
../../tools/sdsenv/Scripts/python run_experiments.py --shapes fish --sets manual --methods P2 --seeds 0
```
- Each shape and handle set gets the bases of all methods from one `landmark_cli --basis` call,
  cached in `runs/<shape>/basis/<set>/` until the scene, the handles, the radius or the CLI
  build change.
- A run is `runs/<shape>/<method>_<set>_seed<s>/`. It is **done** once its `run.json`
  exists, **stale** if that run used another basis or other settings (skipped unless
  `--rerun-stale`, which keeps the old record as `run.stale.json`), **blocked** if an input is
  missing. Seed 0 of everything runs first.
- A failed run keeps its log (`run_sds.log` in its folder), is added to `runs/failures.jsonl`
  and is tried again on the next call, like an interrupted one (no `run.json` yet).
- `--set iters=20` overrides a setting (those runs count as stale against the file's settings,
  so give them their own `--runs-dir`). A handle set can also be `{"per_sheet": k}` in the
  experiment file: k handles per sheet placed by farthest-point sampling, for testing before
  B4's handle files exist.
- Runs load Stable Diffusion from the local cache with `HF_HUB_OFFLINE=1`, so a dropped
  connection can't fail one (a check online did once); `--online` for the first download.
- About 100 s per run (400 steps, 3 views): the 160 runs of §9 take ~4.5 h. Keep the PC from
  sleeping; a sleeping PC pauses the run, which then continues.

## Files

| File | Purpose |
|---|---|
| `scene.py` | loads the exported scene, normalizes coordinates, writes results |
| `pressure.py` | pressure change → heights (full or spectral), regularizer, landmark projection |
| `handle_model.py` | handle factors → heights through the app's methods (`landmark_cli --basis`), regularizer |
| `check_basis.py` | checks each method's response matrix D against the C++ solver |
| `raster.py` | pure-PyTorch rasterizer with differentiable shading and soft silhouette edges |
| `check_renderer.py` | acceptance test of the renderer's gradient: fits the factors to renders of a reachable shape |
| `sds.py` | Stable Diffusion score distillation loss |
| `run_sds.py` | optimization loop, cameras, logging |
| `run_experiments.py` | the experiment matrix: bases once per shape and handle set, skips finished runs |
| `config.py` | settings files (`--config`) and their hashes |
| `configs/` | `default_handles.json` (settings of every run), `experiments.json` (the matrix) |
