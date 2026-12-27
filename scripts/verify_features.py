"""Check that featurize() reproduces the official MP-20 reference feature files.

If it does, the same procedure can be trusted to build the (unpublished) Alex-MP-20
reference features. Run from code/:  python ../scripts/verify_features.py
"""

import json
import sys
from pathlib import Path

import torch
from monty.serialization import loadfn

sys.path.insert(0, str(Path.cwd()))
from src.utils.featurizer import featurize  # noqa: E402
from src.utils.metrics import frechet_distance  # noqa: E402

A = Path("benchmarks/assets")
ref = loadfn(A / "mp_20_all_structure.json.gz")
off_s = torch.load(A / "mp_20_all_structure_features.pt", weights_only=False)
off_c = torch.load(A / "mp_20_all_composition_features.pt", weights_only=False)

feats = featurize(ref, batch_size=2000, device="cuda")
ours_s, ours_c = feats["structure_features"], feats["composition_features"]

res = {}
for name, ours, off in [("structure", ours_s, off_s), ("composition", ours_c, off_c)]:
    off = off.float()
    r = {"ours_shape": list(ours.shape), "official_shape": list(off.shape)}
    if ours.shape == off.shape:
        diff = (ours - off).abs()
        r["max_abs_diff_same_order"] = diff.max().item()
        r["allclose_atol1e-4"] = torch.allclose(ours, off, atol=1e-4)
        r["mean_abs_official"] = off.abs().mean().item()
    r["FMD(ours, official)"] = float(frechet_distance(gen_embeddings=ours, ref_embeddings=off))
    res[name] = r
print(json.dumps(res, indent=1))
