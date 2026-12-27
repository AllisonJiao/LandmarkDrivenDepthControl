"""What Stable Diffusion tells the handles at the default shape, next to what
renders of the real shape tell them (P3, run_sds.py's prompts, cameras, 512 px).

Per handle set it reports, for dL/d(log factor) at factor 1:
  snr      |mean| / rms deviation of single-view gradients (|mean| unbiased)
  cos      between the mean SDS and mean real-shape gradients (1 = SD wants
           the same change); its +- is from splitting the SDS samples in two
  thick    sum of -gradient: > 0 asks for a thicker shape
and what makes relocation_prototype.py comparable to SDS (Adam ignores the
gradient's scale, so only ratios matter):
  noise    --noise level with the same snr as SDS
  weight   the prototype's weight equal to run_sds.py's --reg 100

  python scripts/sds_signal.py --shape lime --samples 160 --out signal.jsonl
"""
import argparse
import json
import random

import numpy as np
import torch

import relocation_prototype as R
from common import ROOT, read_json
from raster import orbit_camera, render
from run_sds import mesh_vertices, sample_view, view_name


def stats(G):
    """Unbiased |mean| and the rms deviation of the rows."""
    m, dev = G.mean(0), np.sqrt(((G - G.mean(0)) ** 2).sum(1).sum() / (len(G) - 1))
    return m, float(np.sqrt(max(m @ m - dev ** 2 / len(G), 0))), float(dev)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", required=True)
    ap.add_argument("--samples", type=int, default=160)
    ap.add_argument("--sets", nargs="+", default=["fps_k4", "ee_k4", "fps_k8", "ee_k8"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from sds import StableDiffusionSDS
    p, s = R.Problem(args.shape), None
    s = p.scene
    cfg = read_json(ROOT / "sds" / "configs" / "default_handles.json")
    exp = read_json(ROOT / "sds" / "configs" / "experiments.json")
    own = exp["shape_settings"].get(args.shape, {})
    drawing, facing = own.get("drawing_view", "front"), own.get("facing", "right")
    sd = StableDiffusionSDS(cfg["model"], R.DEV)
    emb = {v: sd.encode_text(cfg["prompt_template"].format(prompt=exp["prompts"][args.shape], view=v), "")
           for v in ("front", "side", "back")}
    torch.manual_seed(0)
    rng = random.Random(0)

    def vertex_grad(loss_of):
        du = torch.zeros(s.n, device=R.DEV, requires_grad=True)
        loss_of(du).backward()
        return du.grad.cpu().numpy().astype(float)

    def sds_loss(i):
        az, el = sample_view(rng, cfg["front_weight"])
        t_max = 0.98 - 0.48 * (i + 0.5) / args.samples  # the run's whole schedule
        cam = orbit_camera(az, el, cfg["distance"])

        def f(du):
            im = render(mesh_vertices(p.xy, p.heights(du)), p.Fc, cam[0], cam[1], cfg["res"], cfg["res"],
                        edge_width=cfg["edge_width"])
            return sd.loss(im, emb[view_name(az, drawing, facing)], cfg["cfg"], (0.02, t_max))
        return f

    def noise_loss(i):
        def f(du):
            _, im = p.image_loss(du, i % len(p.pool))
            z = torch.nn.functional.interpolate(torch.randn(1, 1, R.RES // 8, R.RES // 8, device=R.DEV), size=R.RES,
                                                mode="bilinear")[0, 0]
            return (im * z).sum()
        return f

    Gs = np.array([vertex_grad(sds_loss(i)) for i in range(args.samples)])
    Gi = np.array([vertex_grad(lambda du, i=i: p.image_loss(du, i)[0]) for i in range(len(p.pool))])
    Gn = np.array([vertex_grad(noise_loss(i)) for i in range(120)])
    for name in args.sets:
        S = p.start(name)
        A = p.rel.response(S) * (2 * s.u0[p.rel.vertices(S)])  # d du / d log f at f = 1
        gs, gi, gn = Gs @ A, Gi @ A, Gn @ A
        ms, ns, ds = stats(gs)
        mi, ni, di = stats(gi)
        _, _, dn = stats(gn)
        want = ni / ns * ds if ns > 0 else np.inf  # deviation the prototype needs
        rec = dict(shape=args.shape, handles=name, samples=args.samples, snr_sds=ns / ds, snr_image=ni / di,
                   cos=cos(ms, mi), cos_halves=[cos(gs[::2].mean(0), mi), cos(gs[1::2].mean(0), mi)],
                   self_cos=cos(gs[::2].mean(0), gs[1::2].mean(0)),
                   thick_sds=float(-ms.sum() / np.abs(ms).sum()), thick_image=float(-mi.sum() / np.abs(mi).sum()),
                   noise=float(np.sqrt(max(want ** 2 - di ** 2, 0)) / dn), weight=cfg["reg"] * ni / ns if ns > 0 else None,
                   grad_sds=ns, grad_image=ni)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{args.shape:12s} {name:6s} snr SDS {rec['snr_sds']:.3f} image {rec['snr_image']:.2f} | cos {rec['cos']:+.2f} "
              f"(halves {rec['cos_halves'][0]:+.2f} {rec['cos_halves'][1]:+.2f}, SDS with itself {rec['self_cos']:+.2f}) | "
              f"thicker: SDS {rec['thick_sds']:+.2f} image {rec['thick_image']:+.2f} | same as SDS: noise {rec['noise']:.1f} "
              f"weight {rec['weight'] or 0:.0f}", flush=True)


if __name__ == "__main__":
    main()
