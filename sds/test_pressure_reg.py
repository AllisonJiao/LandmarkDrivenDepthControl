"""CPU checks for the cached pressure penalty on the experimental bases."""
import unittest
import numpy as np
import torch
from handle_model import ROOT, HandleModel, load_basis
from scene import Scene


class PressurePenaltyTest(unittest.TestCase):
    def test_direct_energy_and_gradient(self):
        for shape in ("blub", "lime"):
            root = ROOT / "targets" / shape
            scene = Scene(root/"scene.json")
            I = scene.interior
            M = scene.M[I]
            for k in (4, 8, 16):
                with self.subTest(shape=shape, k=k):
                    basis = load_basis(root/"basis"/f"fps_k{k}"/"basis_P3.json")
                    model = HandleModel(scene, basis, device="cpu")
                    model.prepare_pressure(scene)
                    self.assertEqual(model.pressure_energy().item(), 0.)
                    theta = np.linspace(-.22, .28, len(basis.vertices))
                    model.set_log_factors(theta)
                    energy = model.pressure_energy()
                    energy.backward()

                    def direct(t):
                        du = basis.D @ (np.expm1(2*t)*scene.u0[basis.vertices])
                        dp = (scene.L @ du)[I] / M
                        return np.average(dp**2, weights=M)

                    eps = 1e-5
                    grad = [(direct(theta+d)-direct(theta-d))/(2*eps)
                            for d in eps*np.eye(len(theta))]
                    np.testing.assert_allclose(energy.item(), direct(theta), rtol=2e-6)
                    np.testing.assert_allclose(model.theta.grad.numpy(), grad, rtol=1e-4, atol=2e-6)

    def test_shared_scale_and_anchors(self):
        root = ROOT / "targets" / "blub"
        scene = Scene(root/"scene.json")
        basis = load_basis(root/"basis/fps_k4/basis_P3.json")
        basis.anchors[0] = True
        model = HandleModel(scene, basis, device="cpu", shared_scale=True)
        model.prepare_pressure(scene)
        with torch.no_grad():
            model.shared.fill_(.15)
        model.pressure_energy().backward()
        self.assertEqual(model.factors()[0].item(), 1.)
        torch.testing.assert_close(model.shared.grad, model.theta.grad.sum())


if __name__ == "__main__":
    unittest.main()
