"""Pressure diagnostics and target-free post-fit smoothing of saved P3 results."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.stats import rankdata
from score_local import OUT, SHAPES, reconstructions, write, ev, LocalMetrics

ERRORS = ("relief_rmse_px", "normal_mae_deg", "depth_px")
ENERGIES = ("magnitude", "variation", "free_rim")


def operators(scene, D):
    I = scene.interior
    P = (scene.L @ D)[I] / scene.M[I, None]
    L = scene.L[I][:, I]
    K = -L
    # The exported cotangent operator has nonnegative interior edge weights.
    coo = L.tocoo()
    assert coo.data[coo.row != coo.col].min() >= -1e-8
    KP = K @ P
    free = KP - np.asarray(K.sum(axis=1))*P
    def gram(A, B):
        Q = A.T @ B
        return (Q + Q.T)/2
    return (gram(D, scene.M[:, None]*D),
            dict(magnitude=gram(P, scene.M[I, None]*P),
                 variation=gram(P, KP), free_rim=gram(P, free)))


def smooth(G, Q, r, fraction):
    """Proximal fit in mass-weighted u at equal distance from the saved fit."""
    Q = Q * (np.trace(G) / np.trace(Q))
    def fit(x):
        return np.linalg.solve(G + np.exp(x)*Q, G @ r)
    def residual(x):
        dr = fit(x) - r
        return dr @ G @ dr - fraction**2*(r @ G @ r)
    x = fit(brentq(residual, -40, 40))
    np.testing.assert_allclose((x-r) @ G @ (x-r), fraction**2*(r @ G @ r), rtol=1e-6)
    assert x @ Q @ x <= r @ Q @ r
    return x


def evaluate(shape):
    cache = {}
    local = None
    for s, gt, valid, union, v, h, depth, key in reconstructions(shape):
        if local is None:
            local = LocalMetrics(s, gt, valid, union)
            thickness = ev.Target(shape).max_thickness
        m, k = key["method"], key["per_sheet"]
        if (m, k) not in cache:
            D, ids = ev.load_basis(Path(ev.TARGETS)/shape/'basis'/f'fps_k{k}'/f'basis_{m}.json')
            np.testing.assert_array_equal(ids, v)
            cache[m,k] = D, *operators(s, D)
        D, G, penalties = cache[m,k]
        du = h*abs(h)-s.u0
        r = np.linalg.lstsq(D, du, rcond=None)[0]
        np.testing.assert_allclose(D @ r, du, atol=1e-10)
        if key["condition"] == "default":
            r[:] = 0
        def record(which, fraction, x):
            u = s.u0 + D @ x
            z = np.sign(u)*np.sqrt(abs(u))
            errs = local.summarize(local.details(z))
            e = ev.depth_error(s, z, gt, valid, thickness)["mean_px"]
            energies = {name: x @ Q @ x for name, Q in penalties.items()}
            assert min(energies.values()) >= -1e-9
            if which != "original":
                assert (1+x/s.u0[v]).min() >= ev.F_MIN**2 and not (u*s.u0<0).any()
            return dict(**key, penalty=which, fraction=fraction, **energies, **errs,
                        depth_px=e, crossings=int((u*s.u0<0).sum()),
                        min_factor_sq=float((1+x/s.u0[v]).min()))
        base = record("original", 0, r)
        np.testing.assert_allclose(base["depth_px"], depth, atol=1e-6)
        yield base
        if m == "P3" and key["condition"] == "sds":
            for f in (.10, .25):
                yield record("shrink", f, (1-f)*r)
                for name, Q in penalties.items():
                    yield record(name, f, smooth(G, Q, r, f))


def summarize(rows):
    trials = [r for r in rows if r["method"] == "P3" and r["condition"] == "sds"]
    def matrix(penalty, fraction):
        chosen = {(r["shape"], r["per_sheet"], str(r["seed"])): r for r in trials
                  if r["penalty"] == penalty and r["fraction"] == fraction}
        return np.array([[[[chosen[s,k,i][m] for m in (*ENERGIES, *ERRORS)]
                           for i in ("0", "1")] for k in (4, 8, 16)] for s in SHAPES])
    base = matrix("original", 0)
    # Equal-weight within-shape rank correlations. Avoid pooling energy scales.
    ranks = np.array([np.corrcoef(rankdata(a.reshape(6, 6), axis=0).T)[:3, 3:]
                      for a in base])
    paired = np.diff(base, axis=2).squeeze(axis=2)
    corr = []
    for j, name in enumerate(ENERGIES):
        for i, metric in enumerate(ERRORS):
            coefs = ranks[:, j, i]
            corr.append(dict(energy=name, metric=metric, mean_rho=coefs.mean(),
                             concordant_seed_pairs=int((paired[:,:,j]*paired[:,:,3+i]>0).sum()),
                             **dict(zip(SHAPES, coefs))))
    write("pressure_correlations.csv", corr)
    out = []
    for fraction in (.10, .25):
        for name in ("shrink", *ENERGIES):
            change = (matrix(name, fraction)-base)[:,:,:,3:]
            groups = {"all": change, **dict(zip(SHAPES, change)),
                      **dict(zip(("k4","k8","k16"), change.swapaxes(0,1)))}
            for group, a in groups.items():
                delta = a.reshape(-1, 3)
                out.append(dict(penalty=name, fraction=fraction, group=group, n=len(delta),
                                **{"delta_"+m: x for m,x in zip(ERRORS, delta.mean(0))},
                                **{"wins_"+m: x for m,x in zip(ERRORS, (delta<0).sum(0))},
                                wins_all=(delta<0).all(1).sum(), worst_depth=delta[:,2].max()))
    write("pressure_changes.csv", out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for name in SHAPES for r in evaluate(name)]
    write("pressure.csv", rows)
    summarize(rows)
