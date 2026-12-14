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
3. In the app: **Import SDS result…** with `runs/cloud/result.json`, then keep editing with landmarks.

Without the app, `make_test_scene.py` writes a synthetic inflated ellipse in the same format, and
`check.py --scene <file>` verifies the forward model, the silhouette and the renderer's gradients.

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
