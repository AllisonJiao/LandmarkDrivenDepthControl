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
`check.py --scene <file>` verifies the forward model, the silhouette and the renderer's gradients.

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
| `raster.py` | pure-PyTorch rasterizer with differentiable shading |
| `sds.py` | Stable Diffusion score distillation loss |
| `run_sds.py` | optimization loop, cameras, logging |
| `run_experiments.py` | the experiment matrix: bases once per shape and handle set, skips finished runs |
| `config.py` | settings files (`--config`) and their hashes |
| `configs/` | `default_handles.json` (settings of every run), `experiments.json` (the matrix) |
