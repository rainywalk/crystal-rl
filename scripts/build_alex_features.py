"""Build the Alex-MP-20 reference assets that the official code expects but does not ship.

- alex_mp_20_all_structure.json.gz        : all structures from train.csv + val.csv
  (the training reference; Alex-MP-20 has no test split in the MatterGen release)
- alex_mp_20_all_structure_features.pt    : VAE latent embeddings
- alex_mp_20_all_composition_features.pt  : VAE composition embeddings
  (both produced by the official featurize(), which reproduces the shipped MP-20
  feature files to <1e-5 absolute error)

Run from code/:  python ../scripts/build_alex_features.py
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from monty.serialization import dumpfn
from pymatgen.core import Structure

sys.path.insert(0, str(Path.cwd()))
from src.utils.featurizer import featurize  # noqa: E402

ROOT = Path("data/alex_mp_20")
OUT = Path("benchmarks/assets")
OUT.mkdir(parents=True, exist_ok=True)

structures = []
for split in ["train", "val"]:
    df = pd.read_csv(ROOT / f"{split}.csv", usecols=["cif"])
    structures += [Structure.from_str(c, fmt="cif") for c in df["cif"]]
print(f"loaded {len(structures)} structures", flush=True)

dumpfn(structures, OUT / "alex_mp_20_all_structure.json.gz")
print("saved structures", flush=True)

t0 = time.time()
feats = featurize(structures, model_path="checkpoints/v0.0.1/alex_mp_20/vae/dng_j1jgz9t0_v1.ckpt", batch_size=2000, device="cuda")
for key, name in [("structure_features", "alex_mp_20_all_structure_features.pt"), ("composition_features", "alex_mp_20_all_composition_features.pt")]:
    torch.save(feats[key], OUT / name)
    print(name, list(feats[key].shape), flush=True)
print(f"done in {time.time()-t0:.0f}s")
json.dump({"n": len(structures), "seconds": round(time.time() - t0, 1)}, open(OUT / "alex_features_build_log.json", "w"))
