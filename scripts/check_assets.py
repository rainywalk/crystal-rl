"""Inspect benchmark assets, author-provided DNG structures and checkpoint metadata.

Run from the code/ directory:  python ../scripts/check_assets.py
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monty.serialization import loadfn

CODE = Path.cwd()
sys.path.insert(0, str(CODE))
from src.data.num_atom_distributions import NUM_ATOM_DISTRIBUTIONS  # noqa: E402

ASSETS = CODE / "benchmarks" / "assets"
out = {}

# 1. reference structures / features
ref = loadfn(ASSETS / "mp_20_all_structure.json.gz")
out["mp_20_all_structure"] = len(ref)
for name in ["mp_20_all_structure_features.pt", "mp_20_all_composition_features.pt"]:
    t = torch.load(ASSETS / name, map_location="cpu", weights_only=False)
    out[name] = {"type": type(t).__name__, "shape": list(getattr(t, "shape", []))}
n_csv = {s: len(pd.read_csv(CODE / "data/mp-20" / f"{s}.csv")) for s in ["train", "val", "test"]}
out["mp_20_csv_rows"] = n_csv | {"total": sum(n_csv.values())}


# 2. author DNG structures: atom-count distribution vs. candidate distributions
def dist(counts):
    c = collections.Counter(counts)
    n = sum(c.values())
    return {k: v / n for k, v in sorted(c.items())}


def tv(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys)


alex_train = pd.read_csv(CODE / "data/alex_mp_20/train.csv", usecols=["num_sites"])
cands = {
    "mp-20 (code dict)": {int(k): v for k, v in NUM_ATOM_DISTRIBUTIONS["mp-20"].items()},
    "alex-mp-20 train (computed)": dist(alex_train["num_sites"].tolist()),
}
for name in ["chemeleon2_rl_dng_mp_20", "chemeleon2_rl_dng_alex_mp_20"]:
    sts = loadfn(CODE / "benchmarks/dng" / f"{name}.json.gz")
    d = dist([len(s) for s in sts])
    out[name] = {
        "n": len(sts),
        "TV_distance_to": {k: round(tv(d, v), 4) for k, v in cands.items()},
    }

# 3. checkpoint metadata
for p in sorted((CODE / "checkpoints/v0.0.1").rglob("*.ckpt")):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    hp = ck.get("hyper_parameters", {})
    out[str(p.relative_to(CODE))] = {
        "epoch": ck.get("epoch"),
        "global_step": ck.get("global_step"),
        "lightning": ck.get("pytorch-lightning_version"),
        "hparam_keys": sorted(list(hp.keys()))[:15],
        "vae_ckpt_path": str(hp.get("vae_ckpt_path")),
    }
    del ck

print(json.dumps(out, indent=1, default=str))
