"""Replay archived P3 configs with the additional pressure prior, from repo root."""
import json
import os
from pathlib import Path
import subprocess
import sys
from config import file_hash, load_config, settings_hash

ROOT = Path("sds/runs")
OUT = ROOT / "pressure_p3_w1"
WEIGHT = 1.0


def pairs(weight=WEIGHT, counts=(8, 4, 16)):
    out = ROOT / f"pressure_p3_w{weight:g}"
    for k in counts:
        for seed in (0, 1):
            for shape in ("lime", "blub"):
                tag = f"P3_fps_k{k}_seed{seed}"
                yield shape, k, seed, ROOT/"soft_edges"/shape/tag, out/shape/tag


def run(weight=WEIGHT, counts=(8, 4, 16)):
    for shape, k, seed, src, dst in pairs(weight, counts):
        original = json.loads((src/"run.json").read_text())
        args = original["args"]
        cfg = load_config(args["config"])
        assert settings_hash(cfg) == original["config_sha256"]
        for name in ("basis", "scene"):
            assert file_hash(args[name]) == original[name+"_sha256"]
        cfg["pressure_reg"] = float(weight)
        dst.mkdir(parents=True, exist_ok=True)
        if (dst/"run.json").exists():
            old = json.loads((dst/"run.json").read_text())
            assert old["config_sha256"] == settings_hash(cfg) and old["seed"] == seed
            assert old["basis_sha256"] == original["basis_sha256"] and old["scene_sha256"] == original["scene_sha256"]
            continue
        path = dst/"config.json"
        path.write_text(json.dumps(cfg, indent=2))
        cmd = [sys.executable, "-u", "sds/run_sds.py", "--config", str(path), "--out", str(dst)]
        for name in ("scene", "shape", "method", "basis", "handles", "seed"):
            cmd.extend(["--"+name, str(args[name])])
        print(dst, flush=True)
        with open(dst/"run_sds.log","w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, "HF_HUB_OFFLINE":"1"})


if __name__ == "__main__":
    if sys.argv[1:] == ["--sweep"]:
        for weight in (5, 10, 20):
            run(weight, (8,))
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("usage: run_pressure_pairs.py [--sweep]")
