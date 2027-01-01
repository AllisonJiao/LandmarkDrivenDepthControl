"""Cross-check the web solver against the saved fixed-pressure Python fits."""
import csv
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check():
    cli = ROOT/"build/web/cli/landmark_cli.js"
    with (ROOT/"results/local_shape/fixed_pressure/fits.csv").open() as f:
        rows = list(csv.DictReader(f))
    with tempfile.TemporaryDirectory(dir=ROOT/"build") as tmp:
        scene = Path(tmp)/"input.json"

        def solve(percent):
            subprocess.run(["node",str(cli),"--scene",str(scene),"--methods","P3",
                            "--pressure-reduction",str(percent),"--out-dir",tmp],
                           stdout=subprocess.DEVNULL,check=True)
            return json.loads((Path(tmp)/"result_P3.json").read_text())

        for shape,k in (("lime",4),("blub",8),("kiwi",16),("killer_whale",8),("avocado",4)):
            target = ROOT/"targets"/shape
            data = json.loads((target/"scene.json").read_text())
            basis = json.loads((target/f"basis/fps_k{k}/basis_P3.json").read_text())
            factors = {int(r["reduction_pct"]):json.loads(r["factors"]) for r in rows
                       if r["shape"]==shape and int(r["per_sheet"])==k and r["seed"]=="0"}
            data["landmarks"] = [dict(vertex=v,factor=f) for v,f in zip(basis["handles"],factors[0])]
            scene.write_text(json.dumps(data))
            for level in (0,40,60):
                fit = solve(level)
                energy = np.dot(fit["M"],np.square(fit["dp"]))
                if not level:
                    original = energy
                np.testing.assert_allclose(energy/original,1-level/100,atol=1e-7)
                np.testing.assert_allclose([l["factor"] for l in fit["landmarks"]],
                                           factors[level],atol=1e-6)
            print(shape,k,"passed")
        data["landmarks"][0]["anchor"] = True
        scene.write_text(json.dumps(data))
        before, after = solve(0),solve(60)
        v = data["landmarks"][0]["vertex"]
        np.testing.assert_allclose(before["h"][v],after["h"][v],atol=1e-7)
        print("anchor passed")


if __name__=="__main__":
    check()
