#!/usr/bin/env python3
"""Generate Alex-MP-20 phase diagram following official README method."""
import os
import sys
import gzip
import pickle
import lmdb
from pathlib import Path

from pymatgen.core import Structure, Composition
from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram, PDEntry

def main():
    # Load Alex-MP-20 structures
    print("Loading Alex-MP-20 structures...")
    alex_struct_path = Path("benchmarks/assets/alex_mp_20_all_structure.json.gz")

    with gzip.open(alex_struct_path, "rt") as f:
        import json
        alex_data = json.load(f)

    print(f"Loaded {len(alex_data)} Alex-MP-20 structures")

    # Extract compositions
    compositions = set()
    for item in alex_data:
        struct = Structure.from_dict(item)
        comp = struct.composition.reduced_composition
        compositions.add(str(comp))

    print(f"Found {len(compositions)} unique compositions")

    # Load MatterGen reference convex hull data
    print("Loading MatterGen reference...")
    ref_path = Path("/root/autodl-tmp/chemeleon2/data/benchmarks/reference_MP2020correction.gz")

    if not ref_path.exists() or ref_path.stat().st_size < 1000:
        print(f"ERROR: {ref_path} missing or incomplete")
        return 1

    # Deserialize LMDB from gzip
    with gzip.open(ref_path, 'rb') as gz_file:
        lmdb_bytes = gz_file.read()

    # Write to temp file and open with LMDB
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix='.lmdb') as tmp:
        tmp.write(lmdb_bytes)
        tmp_path = tmp.name

    reference = {}
    env = lmdb.open(tmp_path, readonly=True, lock=False)
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            comp_str = key.decode('utf-8')
            data = pickle.loads(value)
            reference[comp_str] = data
    env.close()
    os.unlink(tmp_path)

    print(f"Loaded reference with {len(reference)} compositions")

    # Build phase diagram entries
    print("Building phase diagram entries...")
    all_entries = []

    for comp_str in compositions:
        comp = Composition(comp_str)
        if comp_str in reference:
            ref_data = reference[comp_str]
            # Create PDEntry from reference data
            entry = PDEntry(comp, ref_data["energy"])
            all_entries.append(entry)
        else:
            print(f"  Warning: {comp_str} not in reference")

    print(f"Created {len(all_entries)} entries for phase diagram")

    # Create PatchedPhaseDiagram
    print("Building PatchedPhaseDiagram...")
    ppd = PatchedPhaseDiagram(all_entries)

    # Save
    output_path = Path("benchmarks/assets/ppd-alex_mp_20_entries_uncorrected_250730.pkl.gz")
    print(f"Saving to {output_path}...")

    with gzip.open(output_path, "wb") as f:
        pickle.dump(ppd, f)

    print(f"Done! Saved {len(ppd.all_entries)} entries")
    print(f"File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")

    return 0

if __name__ == "__main__":
    sys.exit(main())
