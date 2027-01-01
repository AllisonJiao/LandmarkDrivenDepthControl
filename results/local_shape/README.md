# Local geometry in the soft-edge runs

Run these commands from the project root with NumPy, SciPy and Pillow installed.
The replay requires the local soft_edges run records, score tables and exported
bases. It checks basis hashes, handle order and agreement with archived depth
scores to 0.01 px. It uses the app's signed square root and saved SDS factors.
The depth oracle uses archived factors rounded to five decimal places.

```sh
python sds/test_local_metrics.py
python sds/score_local.py
python sds/plot_local.py
```

The standard evaluate.py evaluation also writes both metrics and valid counts
at active handles. No optimization objective changed.

## Reading the plots

Each plot shows P3 with 4, 8 and 16 handles per sheet. Each shape averages
the two seeds. The top row averages the five shapes equally. The small points
show seed 0 on the left and seed 1 on the right. Each column shares a vertical
scale across shapes, with a faint baseline at zero. Lower is better.

- [Fixed sites](fixed.png) uses the union of all FPS handles, 32 candidate
  locations per shape. Compare counts here to hold sampling constant.
- [Active handles](active.png) measures only the locations used in each fit.
  Coverage and locations change with count. For lime at 4 per sheet, only
  4 of 8 sites are valid.
- [scores.csv](scores.csv) includes P2 at 8, P3 at all three counts, default
  inflation and the original depth oracle. Filter by scope before averaging.
- [sites.csv](sites.csv) records outward relief, reference relief, signed
  difference and normal error per site. NaN means unavailable.

## Definitions

Distances use the flat mesh's mean unique edge length. Neighborhoods are
Euclidean in drawing coordinates and restricted to the same sheet. They can
span nearby branches of a narrow shape. These are geometric neighborhoods,
independent of the pressure basis. Both metrics require a valid center under
the standard two-hit depth mask and give equal weight to eligible centers.

Relief is the outward height of the center above an area-weighted plane fitted
to valid vertices 3–5 edge lengths away. The ring must surround the center
(maximum angular gap below 180 degrees). This stricter rule excludes partial
rings used in the exploratory Blub fit. Report the RMS of predicted minus
target relief in canvas pixels. A negative difference means less outward
relief than the target, which alone does not establish a pit.

Normal error is the angle between corresponding triangle normals in degrees.
Use faces with three valid samples and centroid within four edge lengths.
Average by projected triangle area within each patch, then across centers.
Overlapping patches can include the same triangle. Across the five fixed
sets, 144 of 160 centers support relief and 148 support normals.

## Surface maps and paired comparisons

Run `python sds/surface_maps.py` after scoring. Open [surfaces.html](surfaces.html)
in a browser. The page works offline. Select a shape and a reconstruction,
then drag to rotate all 12 views together. Run `python sds/surface_plates.py`
with Node.js and Pillow to export the five seed-0 PNGs.

Each column uses a common scale across all shapes and counts. Values beyond
the displayed range saturate. The shading depends on the viewing angle.
Relief is signed, unlike the summary RMSE. A triangle is gray when any vertex
lacks support for that metric. Pressure is the solver's outward change
`-sign(h0) M^-1 L (u-u0)` on interior rows, zero on the rim. Height is
`sign(h0) (h-h0) R` in canvas pixels. The default has zero change in both.

[gaps.csv](gaps.csv) compares the mean of both SDS seeds with the depth-fit
oracle at identical handles. Each gap is SDS minus oracle. Negative values
favor SDS. The final three rows weight shapes equally. Site summaries use
the fixed union even though the surface colors use dense neighborhoods.

## Which pressure penalty to test first

Run `python sds/pressure_study.py` to regenerate [energies and errors](pressure.csv),
[within-shape correlations](pressure_correlations.csv) and [paired changes](pressure_changes.csv).
The original rows include the 30 P3 and 10 P2 SDS fits, defaults and depth
oracles. Only P3 has a complete handle-count sweep. All comparisons below use
the same 30 original P3 fits and fixed evaluation sites.

For interior vertices I, let P = (L D)[I] / M[I] with division by row,
and K = -L[I,I]. For saved handle targets r the change in pressure is P r.
The magnitude matrix is Pᵀ M_I P. Variation uses Pᵀ K P, setting pressure
change to zero on the rim. The free-rim check subtracts diag(K 1) from K to
drop boundary edges. This barely changed the observed smoothing results.
Use normalized scene coordinates. Raw sums depend on the mesh, so rank
each shape's six SDS runs separately and average the five Spearman coefficients.
Concordance counts how often the higher-energy seed has higher error among
the 15 matched shape/count pairs. The repeated measurements are exploratory.

### Target-free post-processing

For each penalty matrix Q, solve (G + λ Q)x = G r with G = Dᵀ M D.
Choose λ separately per fit so that the mass-weighted norm of D(x−r) equals
10% or 25% of the norm of Dr. This matches displacement in signed squared
height across penalties. The percentage is neither a training weight nor a
percentage change in height. Uniform shrinkage x = (1−fraction)r is the control.
No reference depths enter the adjustment. The script checks the achieved
budget, positive feasible factors and absence of sheet crossings.

At 10%, magnitude reduced relief RMSE by 0.808 px, normal error by 0.486°
and depth RMSE by 0.459 px on average. Both penalties improved all three
on 22/30 fits. Magnitude improved normals on 29/30 and variation on 27/30.
At 25% both reduced mean errors further but with larger worst-case depth
regressions. Start with the 10% magnitude adjustment as a baseline for a
paired in-loop SDS experiment. These are post-fit measurements on five
shapes, with no independent validation of the penalty choice.
