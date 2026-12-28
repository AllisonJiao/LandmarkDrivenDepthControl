"""Continuous handle positions for an optimization loop (P3, fixed count).

Every handle pair has a continuous position c (canvas px). Handles are only ever
PLACED at mesh vertices: each step snaps c to a vertex, and the shape, the
renders and the errors use the snapped handle. c just accumulates small moves.

Everything reads one map. With a = dL/du at every vertex (current render against
reference), y = K a says how the loss reacts to a handle anywhere:
    du = sum_k alpha_k K[:, c_k]   =>   dL/dalpha_k = y(c_k)
                                        dL/dc_k     = alpha_k grad y(c_k)
  select   first positions: greedy + swaps to reproduce a wanted change
  slide    move c against dL/dc (summed over the front/back pair), Adam-scaled
  jump     move the ONE handle whose relocation helps most, if it helps enough

Snapping rules (snap):
  1 a handle goes to the nearest allowed vertex
  2 it leaves its vertex only for one closer by HOLD mean edges, so that a
    position half-way between two vertices doesn't flip back and forth
  3 if two handles want one vertex, the closer gets it (then the stronger, then
    the lower index); the other takes its next nearest free vertex
Allowed: relocate.py's candidates, >= 2 mean edges from the outline.
"""
import numpy as np
from matplotlib.tri import Triangulation

HOLD = 0.1


class Slider:
    def __init__(self, rel, mean_edge):
        self.rel, self.edge, s = rel, mean_edge, rel.scene
        self.P = s.V_input[:, :2].astype(float)
        self.XY = self.P[rel.F]                     # by local index
        front = np.zeros(s.n, bool)
        front[rel.F] = True
        F = np.asarray(s.F)
        F = F[(front | s.is_fixed)[F].all(1) & front[F].any(1)]
        self.faces, p = F, self.P[F]
        d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        area2 = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        # gradient of a linear function on each face = sum_j value_j * B_j
        rot = lambda e: np.c_[-e[:, 1], e[:, 0]]    # noqa: E731
        self.B = np.stack([rot(p[:, 2] - p[:, 1]), rot(p[:, 0] - p[:, 2]), rot(p[:, 1] - p[:, 0])], 1) / area2[:, None, None]
        self.area = np.abs(area2)
        self.total = np.bincount(F.ravel(), np.repeat(self.area, 3), s.n)
        self.find = Triangulation(*self.P.T, F).get_trifinder()

    # --- the map ---
    def slope(self, y, c):
        """Gradient of the front-sheet fields y (n_front x q) at the points c:
        (len(c), q, 2). Averaged to the vertices, then interpolated, so that it
        doesn't jump between faces."""
        full = np.zeros((self.rel.scene.n, y.shape[1]))
        full[self.rel.F] = y
        g = np.einsum("fjq,fjx->fqx", full[self.faces], self.B) * self.area[:, None, None]
        out = np.zeros((len(c), y.shape[1], 2))
        t = np.asarray(self.find(*np.asarray(c).T))
        need = np.unique(self.faces[t[t >= 0]])
        at = {}
        for v in need:
            at[v] = g[(self.faces == v).any(1)].sum(0) / self.total[v]
        for k, f in enumerate(t):
            if f >= 0:
                v = self.faces[f]
                w = np.linalg.solve(np.vstack([self.P[v].T, np.ones(3)]), [*c[k], 1.0])
                out[k] = sum(w[j] * at[v[j]] for j in range(3))
        return out

    def strengths(self, S, theta):
        """alpha (k x 2): du = K[:, S] alpha per sheet."""
        rel, k = self.rel, len(S)
        r = (np.exp(2 * np.asarray(theta)) - 1) * rel.scene.u0[rel.vertices(S)]
        return np.linalg.solve(rel.K[np.ix_(S, S)], r.reshape(2, k).T)

    def position_gradient(self, S, theta, a, c):
        """dL/dc (k x 2), strengths held."""
        return np.einsum("ks,ksx->kx", self.strengths(S, theta), self.slope(self.rel.K @ self.rel.split(a), c))

    # --- snapping ---
    def snap(self, c, current=None, strength=None):
        rel, k = self.rel, len(c)
        d = np.linalg.norm(self.XY[rel.cand][None] - np.asarray(c)[:, None], axis=2)
        if current is not None:
            for i, v in enumerate(current):
                d[i, np.searchsorted(rel.cand, v)] -= HOLD * self.edge
        power = np.zeros(k) if strength is None else np.abs(strength).sum(1)
        wish = sorted((round(float(d[i, j]), 9), -float(power[i]), i, int(rel.cand[j]))
                      for i in range(k) for j in np.argsort(d[i], kind="stable")[:k + 1])
        S, used = [None] * k, set()
        for _, _, i, v in wish:
            if S[i] is None and v not in used:
                S[i] = v
                used.add(v)
        return S

    def inside(self, c):
        """Positions pulled back to the allowed region."""
        A = self.XY[self.rel.cand]
        c = np.array(c, float)
        for k in range(len(c)):
            d = np.linalg.norm(A - c[k], axis=1)
            if d.min() > self.edge:
                c[k] = A[np.argmin(d)]
        return c

    # --- choosing positions ---
    def select(self, target, k):
        """k positions that best reproduce the change `target` (front, back)."""
        S, Y = [], self.rel.sw[:, None] * target
        for _ in range(k):
            g = self.rel.gains(S, Y)
            g[np.searchsorted(self.rel.cand, S)] = -1
            S.append(int(self.rel.cand[np.argmax(g)]))
        return self.rel.search(S, target, 0.0)[0]

    def jump(self, S, theta, a, fraction, min_gain):
        """(handle, new vertex) of the best single move towards the shape one
        step further, or None. min_gain: as in relocate.py."""
        rel = self.rel
        step = rel.step(a, fraction)
        Y = rel.sw[:, None] * (rel.split(rel.du(S, theta)) + step)
        best = (min_gain * float(((rel.sw[:, None] * step) ** 2).sum()), None)
        for i in range(len(S)):
            rest = S[:i] + S[i + 1:]
            g = rel.gains(rest, Y)
            g[np.searchsorted(rel.cand, rest)] = -1
            j = int(np.argmax(g))
            gain = g[j] - g[np.searchsorted(rel.cand, S[i])]
            if gain > best[0]:
                best = (gain, (i, int(rel.cand[j])))
        return best[1]

    def carry(self, S, theta, new, keep):
        """Log-factors at the new vertices: keep = "shape" refits the current
        shape, "strength" lets the bumps travel with their handles."""
        if keep == "shape":
            return self.rel.refit(new, self.rel.split(self.rel.du(S, theta)))
        r = (self.rel.K[np.ix_(new, new)] @ self.strengths(S, theta)).T.ravel()
        return 0.5 * np.log(np.maximum(1 + r / self.rel.scene.u0[self.rel.vertices(new)], 0.05 ** 2))
