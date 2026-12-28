# Handle selection: transfer to the SDS pipeline

**From:** Student B. **To:** Student A. **Date:** 2026-12-28. **Branch:** `final/evaluation`.

**In one sentence:** choose the handles once, before the factor optimization, from what the reference asks the shape to do ("reference-driven placement"), then run the existing pipeline with those handles.

- The method, experiments and full results: [handle_selection_section.md](handle_selection_section.md).
- This file: what to use, how to connect it, and what is still open.

## 1. What we recommend

| Choice | Recommendation | Reason |
|---|---|---|
| Method | **P3** | lowest error at 4, 8 and 16 handles per sheet |
| Placement | **reference-driven**, selected for the method that will be run | beats FPS in 165 of 165 paired runs and expected error in 163 of 165 (P1, P2 and P3 together) |
| During optimization | keep the positions **fixed**, optimize factors only | moving handles in the loop made these positions slightly worse on average |
| Handles per sheet | your choice; tested at 4, 8, 16 | error falls with more handles, and so does the advantage over FPS |

Mean depth error with P3 after 400 steps, in canvas px, five shapes (default inflation: 24.41 px):

| | 4 per sheet | 8 per sheet | 16 per sheet |
|---|---|---|---|
| FPS | 10.51 | 8.20 | 5.93 |
| Expected error | 8.67 | 7.13 | 6.35 |
| **Reference-driven** | **6.99** | **5.99** | **5.06** |

**What these numbers cover:** the reference was a set of renders of the real shape. Reference-driven placement has **not been run with SD as the reference yet**. That is the main open step (section 5).

## 2. How it works

1. Start from the default inflated mesh, with no handles.
2. For 40 rounds: render 12 random views, compare them with the reference, and take the gradient of that comparison at **every vertex**. Smooth it and bend the whole surface a little in that direction.
3. The sum of these small bends is the *wanted change*: how far each vertex should move.
4. Choose the *k* handle pairs that can best reproduce the wanted change with the chosen method: add the best one at a time, then swap single handles until no swap helps.
5. Throw the bent surface away. Keep only the positions and start the normal factor optimization at factor 1.

No real heights are used, only the image comparison. Each handle is a mirrored front/back pair with two separate factors, always on a mesh vertex at least 2 mean edge lengths from the outline.

## 3. The interface

Selection produces an ordinary handle file, so `run_sds.py`, `run_experiments.py` and the C++ solver need no change to *use* it:

```bash
python sds/run_sds.py --config sds/configs/default_handles.json --scene targets/lime/scene.json --param handles --method P3 --handles <handle file> --prompt "a lime" --out <folder>
```

For the experiment runner, add the set to `handle_sets` in `sds/configs/experiments.json`:

```json
"refdriven_P3_k8": "handles/refdriven_P3_k8.json"
```

Then list the runs without starting them:

```bash
python sds/run_experiments.py --sets refdriven_P3_k8 --methods P3 --dry-run
```

**Two rules:**

- **One set per method.** A set selected for P3 is not good for P1 or P2. Always pass the matching `--methods`.
- **Do not use the committed `refdriven_*` files for SDS results.** They were selected from renders of the *real* shape, so they would leak the answer. They are fine for testing the plumbing. For real results, select again from the SD reference.

## 4. Selecting handles inside your code

The only thing selection needs from the pipeline is one function: given the current change `du` at every vertex, return the gradient of the image comparison with respect to `du`. Everything else exists.

```python
import sys; sys.path[:0] = ["sds", "scripts"]
import numpy as np
from relocate import Relocator
from sliding import Slider
from expected_error_placement import write_set
from greedy_placement import mirror_map

def wanted_change(rel, vertex_gradient, rounds=40, fraction=0.1):
    du = np.zeros(rel.scene.n)                    # normalized u, as in handle_model.py
    for i in range(rounds):
        y = rel.step(vertex_gradient(du), fraction * (1 - i / rounds))
        du[rel.F] += y[:, 0]                      # front sheet
        du[rel.B] += y[:, 1]                      # back sheet
    return rel.split(du)

def place(shape, method, k, vertex_gradient, path):
    rel = Relocator(shape, method)                # method: "P1", "P2" or "P3"
    target = wanted_change(rel, vertex_gradient)
    S = Slider(rel, rel.sheet.mean_edge).select(target, k)
    write_set(rel.sheet, mirror_map(rel.scene), S, path)
    return S
```

I ran this code with real-shape renders on five shape and method pairs at 8 per sheet. It gave the stored placements or ones of nearly the same quality (ideal-factor error within 0.3 px on Blub, 0.04 px elsewhere).

**`vertex_gradient(du)`** takes a NumPy array of length *n* (all vertices, normalized `u`) and returns an array of the same length. There are two ways to write it:

| Form of the reference | What to compute | Status |
|---|---|---|
| **Images at known cameras** (for example a final SD image per view) | squared difference between our render and the image; see `Problem.image_loss` in `scripts/relocation_prototype.py` | tested with real-shape renders |
| **SDS**, as in `run_sds.py` | the SDS loss of the render; see `sds_loss` in `scripts/relocation_sds.py`, which already calculates it as a function of `du` with your prompts, cameras and settings | the loss was run in the relocation test; **not yet used for selection** |

In outline, for either form:

```python
def vertex_gradient(du, views=12):
    x = torch.tensor(du, dtype=torch.float32, device="cuda", requires_grad=True)
    for _ in range(views):
        (view_loss(x) / views).backward()         # one random view, x -> heights -> render -> loss
    return x.grad.cpu().numpy().astype(float)
```

A depth map as the reference would fit the same interface, with a depth difference as the loss. That is not built.

**Good to know:**

- `rel.step` rescales every gradient to a fixed step size (10% of the default thickness, falling linearly to 0), so the loss needs no particular scale.
- Average several views before each step. We used 12.
- The factor regularizer does not apply here, because there are no factors yet.

## 5. Open points for the SD connection

1. **First test I suggest:** P3, 8 per sheet, FPS against reference-driven, the same seeds and settings, on all five shapes. Compare with `sds/evaluate.py`.
2. **Settings to choose for SDS:** the noise-level range during selection, and how many rounds and views. The values 40 and 12 were chosen with renders of the real shape on Blub and the kiwi.
3. **Cost:** 40 × 12 = 480 view evaluations before the loop, against 1,200 in a 400-step run with 3 views, so about 40% more. One selection can be reused for every *k* and for P1, P2 and P3, because only step 4 depends on them.
4. **What we know about positions under SDS:** we tested an earlier strategy, *moving* handles during the loop (P3, 4 per sheet, 5 shapes, 2 seeds). It was better in 6 of 10 pairs, but the mean error went from 15.83 to 17.27 px, mostly because of the lime. That is a different strategy from the one recommended here, but it shows that the SD test has to be run and can't be assumed from the table above.

## 6. Limits

- **P1, P2 and P3 only.** For G1 and G2, placement changed the mean error by at most 0.63 px, so nothing was built for them.
- **Shapes with one part only.** All five targets have one front and one back sheet that mirror each other. Shapes with several overlapping parts are untested, and P2's bump is not yet restricted to its own part in the Python selection code, as it is in the C++ solver.
- **Scenes must be at `targets/<shape>/scene.json`**, because the selection code loads them by shape name.
- **Hard P3 constraints only** (no `--weight`). The P2 radius is read from `default_handles.json`; reselect if it changes.
- **Runs are not bit-identical on the GPU.** Selection is stable on most shapes. Blub varies most: 9.42 to 11.21 px over five seeds with P3 at 4 per sheet.

## 7. Files

| File | Content |
|---|---|
| `sds/relocate.py` | `Relocator`: handle response for P1, P2, P3; gradient smoothing (`step`); greedy gains and swaps |
| `sds/sliding.py` | `Slider.select`: greedy + swaps for a wanted change. The rest (sliding, jumps) is the loop we don't recommend |
| `scripts/expected_error_placement.py` | `FrontSheet.patterns`: how one handle deforms the shape per method; `write_set` |
| `scripts/sliding_prototype.py` | the experiments: `test`, `run`, `place`, `summary` |
| `scripts/reference_placement.py` | the GT-optimized yardstick (uses the real heights; never for SDS) |
| `targets/*/handles/refdriven_<method>_k<k>.json` | reference-driven sets, selected from **real-shape renders** |
| `targets/*/handles/ref_<method>_k<k>.json` | **GT-optimized** sets. Similar name, different thing |
| `results/refdriven_test.jsonl`, `results/refdriven_test_P1P2.jsonl` | every run, with positions, factors and errors |

This work changes none of the SDS files: `run_sds.py`, `run_experiments.py`, `handle_model.py`, `raster.py`, `sds.py` and the configs are the same as on your branch.

**Checks**, for any of the five shapes:

```bash
python scripts/sliding_prototype.py test --shape lime
```

```bash
python scripts/reference_placement.py test --shape lime --method P2
```

**Reproduce one comparison** (add shapes, seeds and methods as needed; no diffusion model is loaded):

```bash
python scripts/sliding_prototype.py run --shape lime --method P3 --k 4 8 16 --starts fps ee refdriven gtopt --modes fixed --seeds 0 --out runs.jsonl
```

These need the SDS Python environment, the built `landmark_cli` and the depth maps (`python sds/targets.py all`).
