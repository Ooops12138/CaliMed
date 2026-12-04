"""Build only the selected chronological 888-drug cohort from raw hospital tables.

Adapted from model_agnostic_calibration's freeze_chronological_experiment.py and
freeze_vocab888.py; historical comparisons and intermediate datasets are omitted.
"""

import gzip
import json
import pickle
from pathlib import Path

import numpy as np

from ..io import new_directory, read_json, require_equal, sha256, write_json
from .clinical import clinical_patients
from .resources import FILES, project_resources, resource_axis

SPLITS = ("train", "dev", "test")
SELECTION_FILES = (
    "patient_splits.json",
    "recommender_splits.json",
    "calibration_split_manifest.json",
    "replacement_audit.json",
)


def selection(root, protocol):
    manifest = read_json(root / "manifest.json")
    if (
        sha256(root / "manifest.json") != protocol["manifest_sha256"]
        or manifest["version"] != protocol["version"]
    ):
        raise ValueError("Cohort manifest does not match the configured frozen dataset")
    for name in SELECTION_FILES:
        if sha256(root / name) != manifest["outputs"][name]:
            raise ValueError(f"Selection file hash mismatch: {name}")
    splits = read_json(root / "patient_splits.json")["splits"]
    counts = {
        "train": protocol["fit_count"] + protocol["select_count"],
        "dev": protocol["fit_count"] + protocol["select_count"],
        "test": protocol["test_count"],
    }
    if set(splits) != set(SPLITS):
        raise ValueError("Expected train/dev/test patient membership")
    for split in SPLITS:
        splits[split] = [str(p) for p in splits[split]]
        if len(splits[split]) != counts[split] or len(set(splits[split])) != counts[split]:
            raise ValueError("Frozen cohort size or patient IDs disagree")
    if len(set().union(*(set(v) for v in splits.values()))) != sum(counts.values()):
        raise ValueError("Patient cohorts overlap")
    rec = read_json(root / "recommender_splits.json")
    for roles in rec.values():
        if set(roles) != {"rec_fit", "rec_select"}:
            raise ValueError("Invalid recommendation roles")
        members = [pid for role in roles.values() for pid in role]
        if (
            len(members) != len(set(members))
            or set(members) != set(splits["train"])
            or len(roles["rec_fit"]) != protocol["fit_count"]
        ):
            raise ValueError("Invalid recommendation fit/select membership")
    calibration = read_json(root / "calibration_split_manifest.json")
    for roles in calibration["splits"].values():
        positions = []
        for spec in roles.values():
            indices = spec["indices"]
            if any(type(i) is not int or not 0 <= i < counts["dev"] for i in indices):
                raise ValueError("Invalid calibration patient index")
            require_equal(
                spec["patient_ids"], [splits["dev"][i] for i in indices], "Calibration patient IDs"
            )
            positions.extend(indices)
        if sorted(positions) != list(range(counts["dev"])):
            raise ValueError("Calibration roles must be disjoint and cover dev")
    audit = read_json(root / "replacement_audit.json")
    if splits[audit["split"]][audit["zero_based_position"]] != audit["replacement_patient_id"]:
        raise ValueError("Frozen replacement patient position mismatch")
    return splits, rec, calibration, audit


def ehr_graph(records, ids, selected, size):
    graph = np.zeros((size, size), dtype=np.float32)
    for pid, sequence in zip(ids, records):
        if pid in selected:
            for visit in sequence:
                drugs = np.unique(np.asarray(visit[2], dtype=np.int64))
                graph[np.ix_(drugs, drugs)] = 1
    np.fill_diagonal(graph, 0)
    return graph


def export(patients, splits, rec_splits, resources, out, protocol):
    parent_drugs, ddi = resource_axis(resources)
    used = {
        d
        for rows in patients.values()
        for p in rows
        for v in p["visits"]
        for d in v["drugbank_ids"]
    }
    drugs = [d for d in parent_drugs if d in used]
    if len(drugs) != protocol["num_drugs"] or set(drugs) != used:
        raise ValueError(
            "Complete visit labels disagree with the expected drug space; refusing clipping"
        )
    vocabulary = {
        "drug_ids": drugs,
        "unknown_index": 0,
        "empty_index": 1,
        "drug_vocabulary_fit_on": "union of all retained train/dev/test visits including history",
        "diagnosis_procedure_fit_on": "train visits only",
    }
    for channel in ("diagnosis", "procedure"):
        vocabulary[channel] = ["<UNKNOWN>", "<EMPTY>"] + sorted(
            {c for p in patients["train"] for v in p["visits"] for c in v[channel + "_codes"]}
        )
    write_json(out / "vocabulary.json", vocabulary)
    indexes = {
        c: {token: i for i, token in enumerate(vocabulary[c])} for c in ("diagnosis", "procedure")
    }
    drug_index = {drug: i for i, drug in enumerate(drugs)}
    records, summaries = {}, {}
    for split in SPLITS:
        rows = patients[split]
        records[split] = []
        labels = np.zeros((len(rows), len(drugs)), dtype=np.uint8)
        for i, patient in enumerate(rows):
            sequence = []
            for visit in patient["visits"]:
                sequence.append(
                    [
                        sorted({indexes[c].get(t, 0) for t in visit[c + "_codes"]}) or [1]
                        for c in indexes
                    ]
                    + [sorted(drug_index[d] for d in visit["drugbank_ids"])]
                )
            labels[i, sequence[-1][2]] = 1
            records[split].append(sequence)
        np.savez_compressed(
            out / f"{split}.npz",
            patient_ids=np.asarray(splits[split]),
            drug_ids=np.asarray(drugs),
            labels=labels,
        )
        with (out / f"patients_{split}.pkl").open("xb") as stream:
            pickle.dump(rows, stream, protocol=4)
        with gzip.open(out / f"patients_{split}.jsonl.gz", "wt", encoding="utf-8") as stream:
            for patient in rows:
                stream.write(json.dumps(patient, ensure_ascii=False, separators=(",", ":")) + "\n")
        with (out / f"records_{split}.pkl").open("xb") as stream:
            pickle.dump(
                {
                    "patient_ids": splits[split],
                    "drug_ids": drugs,
                    "records": records[split],
                    "dataset_version": protocol["version"],
                    "target_labels_sha256": sha256(out / f"{split}.npz"),
                    "medication_channel": "gold supervision; clear current-visit medications before model forward",
                },
                stream,
                protocol=4,
            )
        summaries[split] = {
            "patients": len(rows),
            "visits": sum(len(p["visits"]) for p in rows),
            "positive_labels": int(labels.sum()),
            "invalid_duration_targets": sum(p["visits"][-1]["invalid_duration"] for p in rows),
            "missing_diagnosis_targets": sum(not p["diagnosis_codes"] for p in rows),
        }
    ddi = project_resources(resources, out, drugs, parent_drugs, ddi)
    graphs = {
        "drug_ids": np.asarray(drugs),
        "ddi": ddi,
        "ehr_train6000": ehr_graph(
            records["train"], splits["train"], set(splits["train"]), len(drugs)
        ),
    }
    for seed, roles in rec_splits.items():
        graphs[f"ehr_rec_fit_seed{seed}"] = ehr_graph(
            records["train"], splits["train"], set(roles["rec_fit"]), len(drugs)
        )
    np.savez_compressed(out / "graphs.npz", **graphs)
    return summaries


def build_dataset(raw, cohort, mapping, resources, output, config_path):
    raw, cohort, mapping, resources = map(Path, (raw, cohort, mapping, resources))
    config = read_json(config_path)
    protocol = config["dataset"]
    # Refuse output reuse before reading large raw tables.
    if Path(output).exists():
        raise FileExistsError(output)
    builder_sources = {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}
    splits, rec, calibration, replacement = selection(cohort, protocol)
    patients, source_paths, coverage = clinical_patients(raw, mapping, splits)
    if (
        replacement.get("replacement_target_hadm_id")
        != patients[replacement["split"]][replacement["zero_based_position"]]["target_hadm_id"]
    ):
        raise ValueError("Replacement target admission differs from the frozen selection")
    out = new_directory(output)
    summaries = export(patients, splits, rec, resources, out, protocol)
    write_json(out / "patient_splits.json", {"splits": splits, "patients_disjoint": True})
    write_json(out / "recommender_splits.json", rec)
    write_json(out / "calibration_split_manifest.json", calibration)
    write_json(out / "splits.json", calibration)
    write_json(out / "replacement_audit.json", replacement)
    write_json(
        out / "schema.json",
        {
            "dataset_version": protocol["version"],
            "target_policy": "latest_eligible_prescription",
            "history_policy": "admittime < target admission; admittime <= dischtime <= target admission",
            "diagnosis_procedure_vocabulary": "train visits only; unknown=0, empty=1",
            "drug_vocabulary": "all retained visits across train/dev/test; preserve resource relative order",
            "target_medication_channel": "supervision only",
            "retrospective_coding": True,
            "age_policy": "anchor-age",
            "empty_target_policy": "reject; do not backtrack, delete or replace patients",
            "invalid_target_duration_policy": "retain and flag; exclude invalid visits from history",
        },
    )
    source_paths += (
        [cohort / name for name in (*SELECTION_FILES, "manifest.json")]
        + [resources / name for name in FILES]
        + [Path(config_path)]
    )
    # Pin sources and exported files. Repackaging changes the manifest, never the canonical pin.
    outputs = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    write_json(
        out / "manifest.json",
        {
            "status": "REBUILT",
            "version": protocol["version"],
            "drug_count": protocol["num_drugs"],
            "canonical_manifest_sha256": protocol["manifest_sha256"],
            "target_policy": "latest_eligible_prescription",
            "cohorts": summaries,
            "patients_disjoint": True,
            "graph_train_only": True,
            "vocabulary_train_only_scope": "diagnosis/procedure only",
            "sources": {str(p.resolve()): sha256(p) for p in source_paths},
            "builder_sources": builder_sources,
            "prescription_mapping_coverage": coverage,
            "outputs": outputs,
        },
    )
    config["dataset"]["manifest_sha256"] = sha256(out / "manifest.json")
    write_json(out / "config.json", config)
    return out / "config.json"
