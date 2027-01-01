"""Shape from handle factors: the diffusion model moves only the handles.

Every handle method of the app solves a linear system in its targets, so for k
handles at vertices v_k with factors f_k,

    r_k = (f_k^2 - 1) u0(v_k)          (|h| at v_k becomes f_k |h0|)
    du  = D r                          (n x k, one column per handle)
    h   = sgn(u0) sqrt(sgn(u0) (u0 + du))

D depends on the method (G1, G2, P1, P2, P3), the radius and the weight, but not
on the factors. It comes from the app's own C++ solver (landmark_cli --basis,
LandmarkSolver::responseMatrix), so the optimized shape is exactly what the app
shows for the same factors. Under the scene's normalization (u / R^2) both du
and r scale alike, so D is used as is.

Parameters are s_k = log f_k (f > 0 always; s = 0 is the default inflation for
handles exported at factor 1). Anchors keep their exported factor.
"""

import glob
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CLI = Path(os.environ.get("MM_CLI", ROOT / "build" / "web" / "cli" / "landmark_cli.js"))
METHODS = ("G1", "G2", "P1", "P2", "P3")


def find_node():
    """MM_NODE, else emsdk's node next to the repo (build-web.sh's), else PATH."""
    if "MM_NODE" in os.environ:
        return os.environ["MM_NODE"]
    for pattern in ("node/*/bin/node", "node/*/node.exe", "node/*/bin/node.exe"):
        hits = sorted(glob.glob(str(ROOT.parent / "tools" / "emsdk" / pattern)))
        if hits:
            return hits[-1]
    return "node"


@dataclass
class Basis:
    method: str
    radius: float  # mean edge lengths (G2, P2)
    radius_px: float  # the same radius in canvas pixels
    weight: float | None  # None: hard constraints
    D: np.ndarray  # (n, k)
    vertices: np.ndarray  # (k,) handle vertices
    factors: np.ndarray  # (k,) exported factors
    anchors: np.ndarray  # (k,) bool


def load_basis(path):
    """basis_<method>.json (final_task_division.md §6), which stores D column
    by column (k lists of n)."""
    with open(path) as f:
        d = json.load(f)
    D = np.asarray(d["D"], dtype=np.float64).reshape(d["k"], d["n"]).T
    return Basis(method=d["method"], radius=float(d["radius_edges"]),
                 radius_px=float(d["radius_px"]), weight=d["weight"], D=D,
                 vertices=np.asarray(d["handles"], dtype=np.int64),
                 factors=np.asarray(d["factors"], dtype=np.float64),
                 anchors=np.asarray(d["anchors"], dtype=bool))


def compute_basis(scene_path, methods=("P2",), radius=4.0, weight=None, out_dir=None,
                  radius_px=None):
    """Runs landmark_cli --basis on a scene with landmarks. The G2/P2 radius is
    `radius` mean edge lengths, or `radius_px` canvas pixels when given. Returns
    {method: (basis_path, result_path)}; the result is the CLI's own solve for
    the scene's factors (check_basis.py compares the two)."""
    if not CLI.exists():
        raise FileNotFoundError(f"{CLI} not found: run ./build-web.sh")
    out_dir = Path(out_dir or tempfile.mkdtemp(prefix="mm_basis_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [find_node(), str(CLI), "--scene", str(scene_path), "--out-dir", str(out_dir),
           "--prefix", "handles", "--methods", ",".join(methods), "--basis"]
    cmd += ["--radius-px", str(radius_px)] if radius_px else ["--radius", str(radius)]
    if weight is not None:
        cmd += ["--weight", str(weight)]
    # input="": an empty stdin pipe; Emscripten's NODERAWFS can't stat Windows' NUL
    proc = subprocess.run(cmd, capture_output=True, text=True, input="")
    paths = {m: (out_dir / f"basis_{m}.json", out_dir / f"handles_{m}.json")
             for m in methods}
    missing = [m for m, (b, _) in paths.items() if not b.exists()]
    if proc.returncode != 0 or missing:
        raise RuntimeError(f"landmark_cli --basis failed (exit {proc.returncode}, no basis for "
                           f"{missing}):\n{proc.stdout}\n{proc.stderr}")
    return paths


def place_handles(scene, k_per_sheet, seed=0):
    """Farthest-point sampling of k interior vertices on each sheet (in x, y),
    starting from the sheet's highest vertex. Sheets are the exported
    components (front and back of each part), else the sign of h0."""
    rng = np.random.default_rng(seed)
    labels = scene.component if scene.component is not None else np.sign(scene.h0).astype(int)
    xy = scene.V[:, :2]
    chosen = []
    for sheet in np.unique(labels[scene.interior]):
        idx = scene.interior[labels[scene.interior] == sheet]
        if len(idx) == 0:
            continue
        first = idx[np.argmax(np.abs(scene.h0[idx]) + 1e-9 * rng.random(len(idx)))]
        picked = [first]
        d = np.linalg.norm(xy[idx] - xy[first], axis=1)
        for _ in range(min(k_per_sheet, len(idx)) - 1):
            nxt = idx[np.argmax(d)]
            picked.append(nxt)
            d = np.minimum(d, np.linalg.norm(xy[idx] - xy[nxt], axis=1))
        chosen += picked
    return np.asarray(chosen, dtype=np.int64)


def scene_with_handles(scene_path, vertices, out_path, factors=None, anchors=None):
    """Copy of an exported scene whose landmarks are the given vertices (the
    input landmark_cli needs), at factor 1 and free unless given."""
    with open(scene_path) as f:
        d = json.load(f)
    k = len(vertices)
    factors = np.ones(k) if factors is None else factors
    anchors = np.zeros(k, dtype=bool) if anchors is None else anchors
    d["landmarks"] = [{"vertex": int(v), "factor": float(f), "anchor": bool(a)}
                      for v, f, a in zip(vertices, factors, anchors)]
    with open(out_path, "w") as f:
        json.dump(d, f)
    return out_path


class HandleModel(torch.nn.Module):
    def __init__(self, scene, basis, tau_rel=1e-4, device="cuda", shared_scale=False):
        super().__init__()
        if basis.D.shape[0] != scene.n:
            raise ValueError(f"basis has {basis.D.shape[0]} rows, scene has {scene.n} vertices")
        self.method = basis.method
        self.basis = basis
        u0 = scene.u0
        sign = np.sign(u0)  # 0 on the outline
        free = ~basis.anchors
        # below tau (relative to the median |u0|) the barrier takes over
        self.tau = float(tau_rel * np.median(np.abs(u0[scene.interior])))

        t = lambda a: torch.tensor(a, dtype=torch.float32)
        self.register_buffer("D", t(basis.D))
        self.register_buffer("u0", t(u0))
        self.register_buffer("sign", t(sign))
        self.register_buffer("u0_handles", t(u0[basis.vertices]))
        self.register_buffer("f_fixed", t(basis.factors))
        self.register_buffer("free", torch.tensor(free))
        # M-weighted pieces a regularizer may want (normalized units)
        self.register_buffer("M", t(scene.M))
        self.theta = torch.nn.Parameter(t(np.log(basis.factors[free])))
        self.register_buffer("theta0", self.theta.detach().clone())  # the prior's mean
        # shared_scale: one more log-factor g, added to every free handle's.
        # The shapes and the prior are the same functions of the factors; only
        # the coordinates change. dL/dg is the sum of the handles' gradients, so
        # a change every handle agrees on (overall thicker or thinner) gets the
        # whole image's signal where each theta_k gets about 1/k of it.
        self.shared = torch.nn.Parameter(torch.zeros(())) if shared_scale else None
        self.to(device)

    def log_factors(self):
        """Log-factors of the free handles (theta, plus the shared part if any)."""
        return self.theta if self.shared is None else self.theta + self.shared

    def free_parameters(self):
        return [self.theta] if self.shared is None else [self.theta, self.shared]

    def set_log_factors(self, values):
        """Set the free handles' log-factors; the shared part goes back to 0, so
        theta alone holds them (what theta.npy and factors.json store)."""
        with torch.no_grad():
            self.theta.copy_(torch.as_tensor(values, dtype=self.theta.dtype,
                                             device=self.theta.device))
            if self.shared is not None:
                self.shared.zero_()

    def factors(self):
        f = self.f_fixed.clone()
        f[self.free] = torch.exp(self.log_factors())
        return f

    def targets(self):
        f = self.factors()
        return (f * f - 1) * self.u0_handles

    def du(self):
        return self.D @ self.targets()

    def prepare_pressure(self, scene):
        """Cache area-normalized P' M P for the interior pressure response."""
        I = scene.interior
        mass = scene.M[I]
        P = (scene.L @ self.basis.D)[I] / mass[:, None]
        Q = P.T @ (mass[:, None] * P) / mass.sum()
        self.register_buffer("pressure_Q", self.D.new_tensor((Q + Q.T) / 2))

    def pressure_energy(self):
        r = self.targets()
        return r @ (self.pressure_Q @ r)

    def heights(self):
        """h = sgn(u0) sqrt(v) with v = sgn(u0) u where that is >= tau, and the
        C1 continuation tau exp(v / tau - 1) below it: exact for every shape
        that keeps both sheets on their sides, never a zero gradient (the hard
        clamp's flat patches), never a sheet crossing."""
        v = self.sign * (self.u0 + self.du())
        tau = self.tau
        v = torch.where(v >= tau, v, tau * torch.exp(torch.clamp(v / tau - 1, max=0.0)))
        return self.sign * torch.sqrt(v)

    def regularizer(self):
        """Gaussian prior on the log-factors around where they started (factor 1
        for automatic handles, the app's factors for exported landmarks):
        0.5 mean_k (s_k - s0_k)^2 over the free handles.

        In log space f and 1/f cost the same. The penalty doesn't depend on the
        method, so comparing methods compares only their D. The mean (not the
        sum) keeps --reg's meaning when k changes, since each handle's share of
        the image, and so of the SDS gradient, shrinks about as 1/k."""
        if self.theta.numel() == 0:  # every handle is an anchor
            return self.theta.sum()
        return 0.5 * ((self.log_factors() - self.theta0) ** 2).mean()

    def landmark_error(self):
        """Largest | |h| / |h0| - f | at the handles: 0 for the exact methods,
        nonzero for soft P3 or where the barrier is active."""
        with torch.no_grad():
            h = self.heights()
            v = torch.as_tensor(self.basis.vertices, device=h.device)
            ratio = h[v].abs() / torch.sqrt(self.u0_handles.abs())
            return float((ratio - self.factors()).abs().max())

    def project_landmarks(self):
        """Nothing to project: the handles are the parameters."""

    def factor_table(self):
        f = self.factors().detach().cpu().numpy()
        return [{"vertex": int(v), "factor": float(fk), "anchor": bool(a)}
                for v, fk, a in zip(self.basis.vertices, f, self.basis.anchors)]
