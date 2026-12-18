"""Run settings files, shared by run_sds.py (--config) and run_experiments.py.

A settings file holds run_sds.py options without their leading dashes, e.g.
configs/default_handles.json; keys starting with "_" are notes. A5 tunes the
values and freezes them there, so every experiment runs with the same ones.
"""

import hashlib
import json


def load_config(path):
    """{option dest: value} from a settings file (dashes or underscores)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return {k.replace("-", "_"): v for k, v in d.items() if not k.startswith("_")}


def settings_hash(settings):
    """Identifies the settings a run used. Numbers compare by value (400 and
    400.0 are the same), so the file and argparse's values hash alike."""
    def canon(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    text = json.dumps({k: canon(v) for k, v in settings.items()}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]
