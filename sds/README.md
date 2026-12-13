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

   **Handles only:** `--param handles --method P2` optimizes only the factors of the scene's
   landmarks, through one of the app's handle methods (G1, G2, P1, P2, P3, with `--radius` and
   `--weight` as in the app, or `--radius-px` for the G2/P2 radius in canvas pixels). With `--handles-per-sheet k` it places k handles per sheet itself. This
   needs the command-line tool (`./build-web.sh`), and `MM_NODE` if Node can't be found. The
   regularizer is `0.5 mean (log f - log f_start)^2`, and `--reg` defaults to 100. The run also
   writes `factors.json`, the handles with their optimized factors. `check_basis.py --scene <file>`
   checks the method matrices against the app's solver.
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
