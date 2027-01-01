"""Local geometry on the reference mesh. Distances are in the drawing plane."""
import numpy as np


def face_normals(xy, h, faces):
    """Unit normals with common winding for prediction and reference."""
    p = np.column_stack((xy, h))[faces]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return n / np.linalg.norm(n, axis=1)[:, None]


class LocalMetrics:
    """Cache reference neighborhoods independently of the estimated heights."""
    def __init__(self, scene, target, valid, vertices):
        xy, F = scene.V[:, :2], scene.F
        edges = np.unique(np.sort(np.vstack([F[:, [j, (j+1) % 3]]
                                            for j in range(3)]), axis=1), axis=0)
        edge = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1).mean()
        side = np.sign(scene.h0)
        valid = valid & np.isfinite(target) & ~scene.is_fixed
        tri = F[valid[F].all(axis=1)]
        p = xy[tri]
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        area = abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) / 2
        good = (area > 0) & (side[tri] == side[tri[:, :1]]).all(axis=1)
        tri, area = tri[good], area[good]
        center = xy[tri].mean(axis=1)
        self.xy, self.tri, self.scale = xy, tri, scene.R
        self.ref = face_normals(xy, target, tri)
        self.target = target
        self.patches = []
        for v in vertices:
            s = side[v]
            ring = patch = None
            if valid[v] and s:
                offset = (xy - xy[v]) / edge
                d = np.linalg.norm(offset, axis=1)
                ids = np.flatnonzero(valid & (side == s) & (d >= 3) & (d <= 5))
                # Require samples around the center, avoiding extrapolation at the rim.
                if len(ids) >= 3:
                    angles = np.sort(np.arctan2(offset[ids, 1], offset[ids, 0]))
                    if np.diff(np.r_[angles, angles[0]+2*np.pi]).max() < np.pi:
                        A = np.column_stack((np.ones(len(ids)), offset[ids]))
                        W = A.T * scene.M[ids]
                        ring = ids, np.linalg.solve(W @ A, W)[0]
                faces = np.flatnonzero((side[tri[:, 0]] == s) &
                                       (np.linalg.norm(center - xy[v], axis=1) <= 4*edge))
                if len(faces):
                    patch = faces, area[faces]
            self.patches.append((int(v), s, ring, patch))

    def details(self, h):
        normals = face_normals(self.xy, h, self.tri)
        angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(normals, self.ref), axis=1),
                                       np.sum(normals*self.ref, axis=1)))
        rows = []
        for v, s, ring, patch in self.patches:
            pred = ref = angle = np.nan
            if ring is not None:
                ids, w = ring
                pred, ref = [self.scale*s*(z[v] - w @ z[ids]) for z in (h, self.target)]
            if patch is not None:
                faces, weights = patch
                angle = np.average(angles[faces], weights=weights)
            rows.append(dict(vertex=v, sheet="front" if s > 0 else "back",
                             relief_px=pred, target_relief_px=ref,
                             relief_delta_px=pred-ref, normal_deg=angle))
        return rows

    @staticmethod
    def summarize(rows):
        def values(key):
            arr = np.array([r[key] for r in rows])
            return arr[np.isfinite(arr)]
        r, n = values("relief_delta_px"), values("normal_deg")
        return dict(relief_rmse_px=np.sqrt(np.mean(r*r)) if len(r) else np.nan,
                    normal_mae_deg=n.mean() if len(n) else np.nan,
                    relief_n=len(r), normal_n=len(n))
