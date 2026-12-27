"""Evaluate a set of generated structures with the official Metrics class.

Usage (from code/):
  python ../scripts/eval_structures.py STRUCTURES.json.gz OUT_DIR \
      --reference_dataset=mp-20 --metrics=unique,novel,composition_validity

Writes per-structure CSV (official Metrics.to_csv) and a summary JSON with averages.
MSUN / SUN are computed by the official code per structure (unique & novel & metastable),
not as a product of marginal rates.
"""

import json
import sys
import time
from pathlib import Path

import fire
import numpy as np
from monty.serialization import loadfn

sys.path.insert(0, str(Path.cwd()))
from src.utils.metrics import Metrics  # noqa: E402

ALL = "unique,novel,e_above_hull,composition_validity,structure_diversity,composition_diversity"


def main(
    structures: str,
    out_dir: str,
    reference_dataset: str = "mp-20",
    phase_diagram: str = "mp-all",
    metrics: str = ALL,
    limit: int | None = None,
):
    t0 = time.time()
    sts = loadfn(structures)
    if limit:
        sts = sts[:limit]
    names = metrics.split(",") if isinstance(metrics, str) else list(metrics)
    m = Metrics(
        metrics=names,
        reference_dataset=reference_dataset,
        phase_diagram=phase_diagram,
        metastable_threshold=0.1,
        progress_bar=True,
    )
    res = m.compute(gen_structures=sts)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(str(out / "per_structure.csv"))
    summary = {
        "structures": structures,
        "n": len(sts),
        "reference_dataset": reference_dataset,
        "phase_diagram": phase_diagram if "e_above_hull" in names else None,
        "metrics": names,
        "seconds": round(time.time() - t0, 1),
    }
    for k, v in res.items():
        if k.startswith("avg_"):
            summary[k] = float(v)
    if "e_above_hull" in res:
        summary["n_e_above_hull_nan"] = int(np.isnan(res["e_above_hull"]).sum())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    fire.Fire(main)
