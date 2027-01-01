# Fixed pressure-energy sweep

Run `python sds/fixed_pressure.py` and then `python sds/plot_fixed_pressure.py`
from the repository root using the existing soft-edge P3 run folders and bases.
The second command requires Pillow and Segoe UI or DejaVu Sans.

The 30 baselines cover five shapes, three handle counts per sheet and two
seeds. Each fit starts from the original averaged SDS factors. At reduction
p, the final area-weighted mean squared pressure change is (1 − p/100)
times its starting value. The solve minimizes the mass-weighted squared
change in signed squared height subject to that energy ceiling. It selects
the penalty coefficient by scalar root finding without using reference data.
Each setting is independent. The earlier 10% and 25% adjustment budgets
measured movement in geometry space, a different quantity.

[Fits](fits.csv) contains baseline and adjusted factors, movement percentages,
scores and paired changes. [Summary](summary.csv) groups them by shape and
handle count. A joint win requires all three errors to decrease on one run.
Local errors use fixed FPS sites with the same validity masks as before.
The [heatmap](heatmap.png) shows two-seed mean changes relative to SDS.
The [surface viewer](surfaces.html) compares the baseline, a selectable
intermediate reduction and 60%. The pressure and height maps use default
inflation as their reference. The geometry errors use the real shape.

40% is the strongest fixed setting tied for the most joint wins (23/30).
60% gives the best mean errors, with a larger worst depth regression.
The final summary row uses 30% at four handles and 50% at eight and sixteen.
This exploratory rule was selected on these same results. Its performance
on new shapes remains unknown. All means give each included run equal weight.

## Browser comparison with Python

In Landmarks mode, import a matching pair and use **Export for SDS** at
40%, 0%, 10%, 20%, 30%, 50%, 60% and 40% again. Pass the downloaded
scenes from a single run to the verifier, for example
`python sds/verify_browser_exports.py lime 0 initial.json zero.json final.json`.
It reads the applied percentage in each file. Use `--per-sheet` for counts
other than eight. The comparison checks base vertices, faces, handle IDs,
factors, pressure energy and every signed height against the Python fits.
Repeated percentages must give identical heights.

We tested lime and Blub with eight handles per sheet and seeds 0 and 1.
The original project ZIPs were unavailable, so a temporary browser build
loaded the archived scene vertices, faces and fixed indices immediately
before solver preparation. The file picker, paired import, slider, solver
and export used the app code unchanged. This test covers the workflow
starting from the matching mesh. Reconstructing the original drawing from
its silhouette can give a different triangulation.

Across 32 exports, maximum absolute height differences were below
2e-8 px for lime and 1.8e-8 px for Blub. All four repeats at 40% matched
exactly. Energy reductions agreed within 1e-7 percentage points.
