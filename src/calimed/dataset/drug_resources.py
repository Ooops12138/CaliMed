"""Build the audited least-frequency DDI graph and BRICS molecular resources.

DDI follows TMR's ddi_mimic_topk recipe; chemistry follows the final frozen
dataset recipe. Raw resources are external and are never bundled with code.
"""

import csv
import pickle
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..io import new_directory, sha256, write_json
from .clinical import csv_rows

EFFECT = ("Polypharmacy Side Effect", "Side Effect Name")


def build_ddi(ddi_file, drug_atc_file, drugbank_atc_file, drug_ids):
    counts = Counter(tuple(r[k] for k in EFFECT) for r in csv_rows(Path(ddi_file), EFFECT))
    # Preserve the audited count=28 boundary tie by effect ID, then name.
    selected = sorted(counts, key=lambda effect: (counts[effect], *effect))[:40]
    keep = set(selected)
    atc_to_drugs, cid_to_drugs = defaultdict(set), defaultdict(set)
    for row in csv_rows(Path(drugbank_atc_file), ("atc5", "drugbank_id")):
        if row["atc5"].strip() and row["drugbank_id"].strip():
            atc_to_drugs[row["atc5"].strip()].add(row["drugbank_id"].strip())
    with Path(drug_atc_file).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if row and row[0].strip():
                for atc in row[1:]:
                    cid_to_drugs[row[0].strip()].update(atc_to_drugs[atc.strip()])
    index = {drug: i for i, drug in enumerate(drug_ids)}
    if len(index) != len(drug_ids):
        raise ValueError("Repeated resource drug IDs")
    graph = np.zeros((len(index), len(index)), dtype=np.float32)
    for row in csv_rows(Path(ddi_file), ("STITCH 1", "STITCH 2", *EFFECT)):
        if tuple(row[k] for k in EFFECT) not in keep:
            continue
        for left in cid_to_drugs[row["STITCH 1"]]:
            for right in cid_to_drugs[row["STITCH 2"]]:
                if left in index and right in index and left != right:
                    graph[index[left], index[right]] = graph[index[right], index[left]] = 1
    effects = [
        {"effect_id": e[0], "effect_name": e[1], "count": counts[e]}
        for e in sorted(selected, key=lambda e: (-counts[e], *e))
    ]
    return graph, effects


def build_molecules(smiles_file, drug_ids, out):
    from rdkit import Chem
    from rdkit.Chem import BRICS

    candidates = defaultdict(set)
    for row in csv_rows(Path(smiles_file), ("drugbank_id", "moldb_smiles")):
        if row["moldb_smiles"].strip():
            candidates[row["drugbank_id"]].add(row["moldb_smiles"].strip())
    molecules, fragments, audit = {}, [], []
    for drug in drug_ids:
        valid, used_component = [], False
        for smiles in sorted(candidates[drug]):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            components = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            component = max(components, key=lambda m: (m.GetNumHeavyAtoms(), Chem.MolToSmiles(m)))
            used_component |= len(components) > 1
            canonical = Chem.MolToSmiles(component)
            if canonical not in valid:
                valid.append(canonical)
            if len(valid) == 3:
                break
        molecules[drug] = valid
        found = set()
        for smiles in valid:
            found.update(BRICS.BRICSDecompose(Chem.MolFromSmiles(smiles)))
        fragments.append(found)
        audit.append(
            {
                "drug_id": drug,
                "valid_molecules": len(valid),
                "fragments": len(found),
                "largest_component_used": used_component,
                "missing": not bool(valid),
            }
        )
    fragment_ids = sorted(set().union(*fragments))
    index = {fragment: i for i, fragment in enumerate(fragment_ids)}
    mask = np.zeros((len(drug_ids), len(index)), dtype=np.float32)
    for i, row in enumerate(fragments):
        for fragment in row:
            mask[i, index[fragment]] = 1
    write_json(out / "molecules.json", molecules)
    write_json(out / "fragments.json", fragment_ids)
    np.savez_compressed(out / "substructures.npz", drug_ids=np.asarray(drug_ids), mask=mask)
    write_json(
        out / "molecular_audit.json",
        {
            "drugs": audit,
            "missing_total": sum(r["missing"] for r in audit),
            "policy": "up to 3 canonical molecules; largest connected component; empty lists and zero rows for missing structures",
        },
    )


def build_resources(drugbank, smiles, ddi, drug_atc, drugbank_atc, output):
    out = new_directory(output)
    with Path(drugbank).open("rb") as stream:
        objects = pickle.load(stream)
    drugs = [row["drugbank_id"] for row in objects]
    if (
        not drugs
        or any(not isinstance(d, str) or not d for d in drugs)
        or len(set(drugs)) != len(drugs)
    ):
        raise ValueError("DrugBank records must define a unique ordered resource axis")
    graph, effects = build_ddi(ddi, drug_atc, drugbank_atc, drugs)
    np.savez_compressed(out / "graphs.npz", drug_ids=np.asarray(drugs), ddi=graph)
    write_json(out / "ddi_effect_types.json", effects)
    build_molecules(smiles, drugs, out)
    shutil.copyfile(drugbank, out / "drugbank.pkl")
    write_json(
        out / "manifest.json",
        {
            "sources": {
                name: sha256(path)
                for name, path in {
                    "drugbank": drugbank,
                    "smiles": smiles,
                    "ddi": ddi,
                    "drug_atc": drug_atc,
                    "drugbank_atc": drugbank_atc,
                }.items()
            },
            "ddi_policy": "40 least-frequent side effect types, deterministic cutoff; CID to ATC to DrugBank; symmetric binary adjacency without diagonal",
            "outputs": {p.name: sha256(p) for p in sorted(out.iterdir())},
        },
    )
    return out
