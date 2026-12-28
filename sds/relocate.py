"""Fixed-count handle relocation inside an optimization loop (P3).

The loop moves factors by gradient. Positions are discrete, so every now and
then a relocation chooses them by search:

  1 target   u_now - eta K a, with a = the averaged image gradient dL/du at
             EVERY vertex. K (P3's kernel, scripts/expected_error_placement.py)
             turns it into a smooth change; eta makes the RMS height change a
             given fraction of the default shape's RMS height, because an SDS
             gradient has no scale of its own.
  2 search   move one handle pair at a time to the vertex that best helps to
             reproduce the target, until no move helps enough. The error is in
             height (weights w of FrontSheet) and in units of the step's size,
             so min_gain = 0.01 means "a move must recover 1% of the step".
  3 refit    new factors that best reproduce the CURRENT shape at the new
             positions. The step only votes on positions: its size is
             arbitrary, and putting it into the factors too (refit_to="target")
             made shapes worse at every move on the kiwi.

Handles are mirrored front/back pairs: one position, two factors. Nothing here
uses the GT, the renderer or a diffusion model.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from expected_error_placement import FrontSheet  # noqa: E402
from greedy_placement import mirror_map  # noqa: E402

F_MIN = 0.05  # as evaluate.py's oracle


class Relocator:
    def __init__(self, shape, method="P3"):
        self.sheet = s = FrontSheet(shape)
        self.scene, self.K, self.w, self.cand, self.F = s.scene, s.K, s.w, s.cand, s.F
        self.B = mirror_map(s.scene)[s.F]  # the back vertex under each front one
        self.sw = np.sqrt(self.w)
        # C: what a handle of this method does (K for P3). K stays the smoother
        # of step() and energy_matrix() for every method.
        self.method, self.C = method, s.patterns(method)
        X = self.sw[:, None] * self.C[:, self.cand]
        self.X = X / np.linalg.norm(X, axis=0)
        h0 = s.scene.h0[self.F]
        self.size = float(np.sqrt(2 * (s.scene.M[self.F] @ h0 ** 2)))  # both sheets

    # S: k front handles (local indices). Vectors over handles: front, then back.
    def vertices(self, S):
        return np.r_[self.F[S], self.B[S]]

    def response(self, S):
        """D (n x 2k), the method's response to the handles at S."""
        S, k = list(S), len(S)
        Dk = np.linalg.solve(self.C[np.ix_(S, S)].T, self.C[:, S].T).T
        D = np.zeros((self.scene.n, 2 * k))
        D[self.F, :k], D[self.B, k:] = Dk, Dk
        return D

    def energy_matrix(self, S):
        """A (2k x 2k) with r' A r = the pressure energy dp' M dp of P3's shape
        for the targets r, divided by 4 times that of the constant pressure
        behind the default shape. So 0.5 r' A r = 0.5 (log f)^2 for a uniform
        thickening by f near 1, as in handle_model.py's regularizer, but it
        depends on the shape only, not on which handles describe it."""
        s, F = self.scene, self.F
        p0 = np.median((s.L[F][:, F] @ s.u0[F]) / s.M[F])
        A, k = np.linalg.inv(self.K[np.ix_(S, S)]) / (4 * 2 * p0 ** 2 * s.M[F].sum()), len(S)
        return np.block([[A, np.zeros((k, k))], [np.zeros((k, k)), A]])

    def split(self, field):
        """A field over all vertices as (front, back) columns."""
        return np.c_[field[self.F], field[self.B]]

    def step(self, a, fraction):
        """-eta K a per sheet, scaled to `fraction` of the default's size."""
        y = -self.K @ self.split(a)
        size = np.linalg.norm(self.sw[:, None] * y)
        return y * (fraction * self.size / size) if size > 0 else y

    def gains(self, rest, Y):
        """||weighted target explained by adding each candidate to `rest`||^2."""
        Q = np.linalg.qr(self.sw[:, None] * self.C[:, rest])[0] if len(rest) else np.zeros((len(self.w), 0))
        A = Q.T @ self.X
        left = 1 - (A * A).sum(0)
        R = Y - Q @ (Q.T @ Y)
        ok = left > 1e-8
        return np.where(ok, ((self.X.T @ R) ** 2).sum(1) / np.where(ok, left, 1), -1.0)

    def search(self, S, target, min_gain, max_sweeps=20):
        """Moves for `target` (front, back columns of du). min_gain is absolute."""
        S, Y, moves = list(S), self.sw[:, None] * target, 0
        where = {int(v): j for j, v in enumerate(self.cand)}
        for _ in range(max_sweeps):
            moved = False
            for i in range(len(S)):
                g = self.gains(S[:i] + S[i + 1:], Y)
                g[[where[v] for v in S[:i] + S[i + 1:]]] = -1
                j = int(np.argmax(g))
                if g[j] - g[where[S[i]]] > max(min_gain, 1e-9 * (Y ** 2).sum()):
                    S[i], moved, moves = int(self.cand[j]), True, moves + 1
            if not moved:
                break
        return S, moves

    def refit(self, S, target):
        """Log-factors (front, back) of the best fit to `target` at S."""
        A = np.linalg.lstsq(self.sw[:, None] * self.C[:, S], self.sw[:, None] * target, rcond=None)[0]
        r = (self.C[np.ix_(S, S)] @ A).T.ravel()
        return 0.5 * np.log(np.maximum(1 + r / self.scene.u0[self.vertices(S)], F_MIN ** 2))

    def du(self, S, theta):
        return self.response(S) @ ((np.exp(2 * np.asarray(theta)) - 1) * self.scene.u0[self.vertices(S)])

    def relocate(self, S, theta, a, fraction, min_gain, refit_to="current"):
        """(new S, new theta, moves). Unchanged when no move is worth it."""
        step = self.step(a, fraction)
        now = self.split(self.du(S, theta))
        target = now + step
        new, moves = self.search(S, target, min_gain * float(((self.sw[:, None] * step) ** 2).sum()))
        return (new, self.refit(new, now if refit_to == "current" else target), moves) if moves else (list(S), np.asarray(theta), 0)
