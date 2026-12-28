# Handle selection

*Draft section for the final report. All errors are in canvas pixels; lower is better.*

## 1. The problem

A handle sits on a mesh vertex and carries one factor that scales the height there. A deformation method (P1, P2 or P3) spreads the effect of all handles over the surface. The factors are optimized to match a reference, but the optimization can only reach shapes that the chosen positions allow. For example, a fin with no handle near it is hard to thin without also changing the body.

We therefore ask: **given a sketch, a deformation method and a reference, at which vertices should *k* handles per sheet be placed?** The front and back sheets mirror each other, so each position holds a front/back pair with two independent factors.

A strategy can use up to three sources of information: the triangulated sketch, the way the method deforms the mesh, and the reference. It can also act at two times:

- **Select-once:** all positions are chosen before the optimization and stay fixed.
- **Loop-optimized:** positions change while the factors are being optimized.

## 2. Strategies

| Strategy | Type | Sketch | Deformation method | Reference |
|---|---|---|---|---|
| Farthest-point sampling (FPS) | select-once | yes | | |
| Expected error | select-once | yes | yes (P3) | |
| **Reference-driven placement** | select-once | yes | yes | yes |
| Jumps; sliding + jumps | loop-optimized | yes | yes | yes |
| GT-optimized placement | yardstick | yes | yes | real heights |

**FPS** repeatedly adds the vertex farthest from the handles already chosen. It covers the sketch evenly and knows nothing about the deformation or the target.

**Expected error** asks which handles would leave the smallest error on average over many plausible shape changes. Plausible changes are random smooth pressure changes under the energy that P3 minimizes. Handles are added greedily, then swapped one at a time until no swap helps.

**Loop-optimized strategies** start from a given set. *Jumps* move one handle to a better vertex when the image gradient suggests a large enough gain. *Sliding* also moves each handle continuously along the gradient of the image loss; the handle is snapped to its nearest vertex for every render and every error.

**GT-optimized placement** uses the real heights and searches directly for the positions with the lowest error at ideal factors. It is not a usable method. It shows roughly how much better positions could be. It is the best set our search found, not a proven optimum.

## 3. Reference-driven placement

The idea is to first find out what the reference wants, with no handles in the way, and then choose the handles that can best deliver it.

**Step 1: the wanted change.** Write the surface as u = sgn(h) h², in which all our deformation methods are linear, and start from the default inflation u₀. In each of 40 rounds we render the current surface from 12 random views, compare the renders with the reference, and compute the gradient **a** of the image loss with respect to u at every vertex. The surface then moves by

> Δu ← Δu − η **K a**,  with **K** = **L**⁻¹ **M** **L**⁻ᵀ on each sheet,

where **L** is the Laplacian and **M** the vertex areas. **K** turns the raw gradient into the surface change caused by a smooth change of the inflation pressure. The step size η is set so that each round changes the height by a fixed fraction of the default thickness, from 10% falling linearly to zero. The result is one wanted change per vertex.

**Step 2: the handles.** A handle at vertex *v* can add a multiple of a fixed pattern **c**ᵥ to the surface:

- **P1:** the response to a pressure spike at *v*;
- **P2:** the response to a smooth pressure bump around *v*;
- **P3:** column *v* of **K**.

Choosing *k* handles therefore means choosing the *k* patterns whose combination best reproduces the wanted change. Differences are weighted so that they approximate errors in height. We add the best vertex *k* times, then swap single handles until no swap improves the fit. Candidate vertices lie at least two mean edge lengths from the outline.

**Step 3: the optimization.** The bent surface is discarded. The normal factor optimization starts from the default shape with the chosen positions, which stay fixed.

Only images are compared, so the real heights are never used. The search is greedy with swaps and does not guarantee the best possible set.

## 4. Experiments

**Setup.** Five shapes: killer whale, avocado, lime, Blub (a fish) and kiwi. We use 4, 8 and 16 handles per sheet. The reference is a set of renders of the real shape from known cameras, which isolates handle selection from the generative model. The factors are optimized for 400 steps with 3 random views per step, using the learning-rate schedule and factor averaging of our SDS runs, but no factor regularizer.

The error is the area-weighted RMS height difference to the real shape, averaged over both sheets. P3 was run with five seeds, P1 and P2 with three: 660 fixed-position runs in total. All settings of reference-driven placement were chosen with P3 on Blub and the kiwi. The whale, avocado and lime were not used for that.

### 4.1 Select-once strategies

Mean depth error after optimization. In brackets: the mean over the whale, avocado and lime. The default inflation has an error of 24.41 px.

| Method | Strategy | 4 per sheet | 8 per sheet | 16 per sheet |
|---|---|---|---|---|
| P1 | FPS | 15.12 (13.61) | 13.82 (12.06) | 9.57 (8.05) |
| | Expected error | 11.58 (10.06) | 9.67 (8.32) | 8.51 (7.37) |
| | **Reference-driven** | **10.94 (9.22)** | **9.01 (7.55)** | **7.26 (6.37)** |
| | *GT-optimized* | *10.30 (9.06)* | *8.31 (7.42)* | *6.57 (6.06)* |
| P2 | FPS | 14.36 (12.93) | 12.55 (10.98) | 8.15 (7.13) |
| | Expected error | 10.85 (9.71) | 8.62 (7.80) | 7.35 (6.71) |
| | **Reference-driven** | **9.89 (8.55)** | **7.75 (6.76)** | **6.04 (5.74)** |
| | *GT-optimized* | *9.38 (8.44)* | *7.16 (6.95)* | *5.49 (5.43)* |
| P3 | FPS | 10.51 (9.28) | 8.20 (7.45) | 5.93 (5.92) |
| | Expected error | 8.67 (8.51) | 7.13 (6.92) | 6.35 (6.01) |
| | **Reference-driven** | **6.99 (6.52)** | **5.99 (5.73)** | **5.06 (5.10)** |
| | *GT-optimized* | *6.38 (5.98)* | *5.34 (5.52)* | *4.43 (4.90)* |

![P3: depth error by handle count, five shapes](../results/refdriven_test.png)

*P3, mean over five seeds; thin vertical lines show the range. Figures for [P1](../results/refdriven_test_P1.png) and [P2](../results/refdriven_test_P2.png) are in the repository.*

- **Reference-driven placement is the best usable strategy for every method and handle count.** With the same shape, seed and handle count, it beat FPS in all 165 pairs and expected error in 163. Both exceptions are Blub with P1 at 4 per sheet, by at most 0.28 px.
- **Against expected error**, it lowers the mean error by 16 to 20% with P3, 9 to 18% with P2 and 6 to 15% with P1.
- **P3 is the best deformation method at every handle count**, with every strategy.
- **The gain depends on the shape.** With P3 it is large on the whale (8.33 against 12.88 px for expected error at 4 per sheet) and small on the lime (5.78 against 6.16 px at 16).

### 4.2 Quality of the positions alone

To separate the positions from the optimization, we also compute the error with the best possible factors, fitted to the real shape. The table shows how much of the distance from FPS to GT-optimized placement is covered.

| | 4 per sheet | 8 per sheet | 16 per sheet |
|---|---|---|---|
| P1 | 84% | 83% | 71% |
| P2 | 89% | 83% | 64% |
| P3 | 85% | 70% | 45% |

With few handles, the images are enough to find positions close to the yardstick. With many handles, more room for improvement remains.

### 4.3 The selection must know the deformation method

Positions selected for P3 do not suit P1 and P2. Error with ideal factors:

| Evaluated with | Positions selected for | 4 per sheet | 8 per sheet | 16 per sheet |
|---|---|---|---|---|
| P1 | P3 | 12.95 | 11.13 | 8.71 |
| | P1 | **10.26** | **8.21** | **6.39** |
| P2 | P3 | 11.77 | 9.70 | 7.13 |
| | P2 | **9.09** | **6.96** | **5.27** |

The two selections differ only in step 2; the wanted change is computed in the same way. The positions selected for P3 come from one seed, the others are means over three seeds.

### 4.4 Moving handles during the optimization

P3, five shapes, two seeds:

| Strategy | 4 per sheet | 8 per sheet | 16 per sheet |
|---|---|---|---|
| FPS, fixed | 10.50 | 8.21 | 5.89 |
| FPS + jumps | 7.42 | 6.44 | not run |
| FPS + sliding + jumps | 7.37 | 6.42 | 5.66 |
| Reference-driven + sliding + jumps | 7.16 | 6.25 | 5.46 |
| **Reference-driven, fixed** | **6.92** | **5.92** | **5.12** |

Moving handles repairs a poor start: it lowers the FPS error by about 3 px at 4 per sheet. It does not improve positions that already come from the reference; that combination was better in only 6 of 30 pairs. Continuous sliding added almost nothing over jumps. We therefore select once and keep the positions fixed.

## 5. Limits

- **The reference was rendered from the real shape.** Handle selection with Stable Diffusion as the reference has not been evaluated yet, so these results measure the selection strategy and not the full sketch-and-prompt pipeline.
- **Expected error always uses P3's response.** For P1 and P2 a matched version could be stronger, so that comparison is less even than for P3.
- **Five shapes with one part each.** Sketches with several overlapping parts were not tested.
- **Extra cost.** Selection needs 480 renders, compared with 1,200 in the optimization.
- **Repeatability.** Selection depends on random views. The final error stays within 0.25 px between seeds on four shapes with P3, but ranges from 9.42 to 11.21 px on Blub at 4 per sheet.

## 6. Conclusion

Handle positions can matter as much as handle count: with P3, 4 reference-driven handles per sheet (6.99 px) do better than 8 placed by FPS (8.20 px). The most effective strategy we found is to let the reference bend the whole surface first, and then pick the few handles that best reproduce that change under the chosen deformation method. Moving the handles afterwards brought no further benefit.
