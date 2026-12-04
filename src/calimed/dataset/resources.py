"""Drug-axis projection of external DDI, DrugBank and frozen chemistry resources."""

import pickle

import numpy as np

from ..io import load_npz, read_json, require_equal, sha256, write_json

FILES = (
    "graphs.npz",
    "drugbank.pkl",
    "molecules.json",
    "fragments.json",
    "substructures.npz",
    "molecular_audit.json",
)


def resource_axis(root):
    if (root / "manifest.json").exists():
        manifest = read_json(root / "manifest.json")
        for name in FILES:
            if sha256(root / name) != manifest["outputs"][name]:
                raise ValueError(f"Resource hash mismatch: {name}")
    graphs = load_npz(root / "graphs.npz")
    drugs = graphs["drug_ids"].astype(str).tolist()
    if len(set(drugs)) != len(drugs) or graphs["ddi"].shape != (len(drugs), len(drugs)):
        raise ValueError("Invalid resource drug axis")
    if not np.isfinite(graphs["ddi"]).all() or (graphs["ddi"] < 0).any():
        raise ValueError("Invalid resource DDI graph")
    return drugs, graphs["ddi"]


def project_resources(root, out, drugs, parent_drugs, ddi):
    keep = np.asarray([parent_drugs.index(d) for d in drugs], dtype=np.int64)
    with (root / "drugbank.pkl").open("rb") as stream:
        objects = pickle.load(stream)
    bank = {item["drugbank_id"]: item for item in objects}
    if len(bank) != len(objects) or not set(drugs) <= bank.keys():
        raise ValueError("DrugBank objects do not cover the selected drug axis")
    with (out / "drugbank.pkl").open("xb") as stream:
        pickle.dump([bank[d] for d in drugs], stream, protocol=4)
    all_molecules = read_json(root / "molecules.json")
    molecules = {drug: all_molecules[drug] for drug in drugs}
    if any(
        not isinstance(v, list) or any(not isinstance(s, str) or not s for s in v)
        for v in molecules.values()
    ):
        raise ValueError("Invalid molecular resource")
    structures = load_npz(root / "substructures.npz")
    require_equal(structures["drug_ids"], parent_drugs, "Substructure drug axis")
    fragments = read_json(root / "fragments.json")
    mask = structures["mask"]
    if mask.shape != (len(parent_drugs), len(fragments)) or not np.isin(mask, [0, 1]).all():
        raise ValueError("Invalid substructure mask")
    mask = mask[keep]
    columns = np.flatnonzero(mask.any(axis=0))
    mask = mask[:, columns]
    audit = []
    for drug, row in zip(drugs, mask):
        if not molecules[drug] and row.any():
            raise ValueError("Missing molecular structure must have an empty substructure row")
        audit.append(
            {
                "drug_id": drug,
                "missing": not bool(molecules[drug]),
                "valid_molecules": len(molecules[drug]),
                "fragments": int(row.sum()),
            }
        )
    write_json(out / "molecules.json", molecules)
    write_json(out / "fragments.json", [fragments[i] for i in columns])
    np.savez_compressed(out / "substructures.npz", drug_ids=np.asarray(drugs), mask=mask)
    write_json(
        out / "molecular_audit.json",
        {
            "drugs": audit,
            "drug_count": len(drugs),
            "fragment_count": len(columns),
            "missing_total": sum(v["missing"] for v in audit),
            "policy": "Preserve supplied structures and missingness; remove unused fragment columns; no synthetic SMILES",
        },
    )
    write_json(
        out / "vocabulary_projection.json",
        {
            "parent_drug_count": len(parent_drugs),
            "drug_count": len(drugs),
            "old_column_indices": keep.tolist(),
            "removed_drug_ids": [d for d in parent_drugs if d not in set(drugs)],
            "fragment_old_column_indices": columns.tolist(),
            "target_and_history_labels_lost": 0,
            "vocabulary_uses_dev_test_identity": True,
        },
    )
    return ddi[np.ix_(keep, keep)]
