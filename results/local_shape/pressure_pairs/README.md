# Pressure regularization in the P3 handle loop

The 12 new runs pair lime and Blub with 4, 8 or 16 FPS handles per sheet
and seeds 0 and 1. Each uses the archived soft-edge configuration, 400
Adam steps, three views per step and an average over the final 100 steps.
The baseline comes from the existing soft_edges runs. First-step SDS values
vary slightly even before the penalty has a gradient. Interpret small
differences cautiously. This pilot covers one pressure weight and two shapes.

The existing log-factor prior retains weight 100. The new option
`--pressure-reg 1` adds rᵀ Q r to each optimization step, where
P = (L D)[I] / M[I] with row-wise division over the free interior and
Q = Pᵀ M[I] P / sum(M[I]). The default weight is zero. Weight 1 roughly
matches the median scale of the original factor-prior gradient relative to
the pressure gradient across the saved final fits. No target is used in SDS.

Post 10% and Post 25% adjust the original final factors separately using
the pressure magnitude procedure in [the study](../README.md). These are
budgets in mass-weighted signed squared-height space. They are not equivalent
to the in-loop weight. Average pressure fell 5.8% in-loop, 40.5% at Post 10%
and 70.8% at Post 25%. This compares practical settings at different strengths.

## Outputs

- [Per-run scores and factors](paired.csv) include normalized mean squared
  pressure change, sheet crossings and relative change from the archived fit.
- [Summary](summary.csv) reports paired differences and win counts. Negative
  differences mean reductions. Joint wins use depth, relief and normals.
- [Chart](comparison.png) averages both seeds. [Surface viewer](surfaces.html)
  compares the four alternatives at each count and seed.

At weight 1 the in-loop method won all three errors together in 3/12 pairs.
Post 10% won 7/12, including all six lime pairs. In-loop had the lowest
mean depth error on Blub. Keep in-loop opt-in and use Post 10% as the first
comparison when local accuracy matters. A matched-pressure sweep would
separate the effect of penalty strength from the timing of regularization.

## Reproduce

Run from the repository root with the SDS environment, cached SD 1.5 weights,
archived run folders and the earlier pressure.csv. The runner resumes from
completed runs under sds/runs/pressure_p3_w1 and leaves the originals intact.

```powershell
../tools/sdsenv/Scripts/python.exe sds/test_pressure_reg.py
../tools/sdsenv/Scripts/python.exe sds/run_pressure_pairs.py
python sds/compare_pressure_pairs.py
python sds/plot_pressure_pairs.py
```
