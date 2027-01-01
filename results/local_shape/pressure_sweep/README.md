# P3 pressure sweep at eight handles per sheet

The new runs use weights 5, 10 and 20 on lime and Blub with seeds 0 and 1.
Each has 400 steps, three views per step, a log-factor prior weight of 100
and the original final 100-step averaging. The weight-1 rows reuse the
previous pilot. Each weight reuses the same archived unregularized baseline.

- [All runs](all_runs.csv) includes every in-loop fit and its original.
- [Matched means](summary.csv) includes only pairs where smoothing can reach
  the in-loop pressure energy. Each row reports the number of matched seeds
  or shape-seed combinations. Reduction is the mean of individual percentage
  reductions. It need not equal the percentage change of the mean energies.
- [Per-run scores](matched.csv) includes factors, exact post-fit coefficients,
  and unmatched originals and in-loop fits flagged matched=False.
- [Chart](comparison.png) compares only matched runs at the three new weights.

## Matching

For the original targets r, G = Dᵀ M D, and Q = Pᵀ M_I P / sum(M_I),
where P is the interior pressure response, solve (G + αQ)x = Gr. Use a
scalar root search to choose nonnegative α so xᵀQx equals the in-loop final
energy for the same shape, seed and weight. This preserves the original
signed squared-height field as closely as possible in the mass norm at the
specified pressure ceiling. The pressure fields themselves can differ.
Ground truth is only used for scoring. The matching procedure is an
experiment, not a way to pick a deployment threshold without an in-loop run.

Blub seed 1 at weight 5 and lime seed 1 at weight 1 exceeded original
pressure and cannot be matched with a nonnegative penalty. Of the 11 new
matched pairs, post-processing had lower depth, relief and normal error in
6, 9 and 8 cases, respectively. All observations reuse just two shapes
and two seeds. Small differences can reflect GPU variation.

## Reproduction

From the repo root with the archived soft_edges runs, weight-1 runs and
local model cache present, use the following commands.

```powershell
../tools/sdsenv/Scripts/python.exe sds/run_pressure_pairs.py --sweep
python sds/pressure_sweep.py
python sds/plot_pressure_sweep.py
```
