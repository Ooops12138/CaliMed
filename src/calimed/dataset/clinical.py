"""Latest eligible target, strict pair mapping and already-discharged history."""

import csv
import gzip
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .mapping import normalize_name, normalize_ndc11


def table_path(root, name):
    path = Path(root) / name
    if not path.exists():
        path = path.with_suffix(path.suffix + ".gz")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def csv_rows(path, required):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not set(required) <= set(rows.fieldnames or []):
            raise ValueError(f"Missing CSV columns in {path.name}: {required}")
        yield from rows


def select_timeline(admissions, eligible):
    if not eligible:
        raise ValueError("Patient has no eligible prescription admission")
    target = max(eligible, key=lambda h: (*admissions[h], int(h)))
    start = admissions[target][0]
    history = sorted(
        (h for h, (a, d) in admissions.items() if a < start and a <= d <= start),
        key=lambda h: (admissions[h][0], int(h)),
    )
    return history + [target]


def load_mapping(path):
    mapping = {}
    for row in csv_rows(
        path, ["ndc11", "normalized_name", "resolution_status", "selected_drugbank_ids"]
    ):
        key = row["ndc11"], row["normalized_name"]
        if key in mapping:
            raise ValueError("Duplicate normalized prescription pair")
        status = row["resolution_status"]
        drugs = (
            row["selected_drugbank_ids"].split("|")
            if status in {"resolved_single", "resolved_multi"}
            else []
        )
        if drugs and any(not drug for drug in drugs):
            raise ValueError("Resolved prescription pair has an empty DrugBank ID")
        mapping[key] = status, drugs
    return mapping


def medicine_entries(visits):
    entries = {
        (p["name"], p["ndc"], d)
        for v in visits
        for p in v["prescription_pairs"]
        for d in p["drugbank_ids"]
    }
    return [{"name": n, "ndc": c, "drugbank_id": d} for n, c, d in sorted(entries)]


def clinical_patients(raw, mapping_path, splits):
    """Read MIMIC-IV hospital tables once; never choose targets by mapping success."""
    ids = {pid for patients in splits.values() for pid in patients}
    sources = [
        table_path(raw, name)
        for name in (
            "patients.csv",
            "admissions.csv",
            "prescriptions.csv",
            "diagnoses_icd.csv",
            "procedures_icd.csv",
            "d_icd_diagnoses.csv",
            "d_icd_procedures.csv",
        )
    ]
    patients_file, admissions_file, rx_file, *code_files = sources
    demographics = {}
    for row in csv_rows(patients_file, ["subject_id", "gender", "anchor_age"]):
        if row["subject_id"] in ids:
            if row["subject_id"] in demographics:
                raise ValueError("Duplicate patient demographics")
            demographics[row["subject_id"]] = {"gender": row["gender"], "age": row["anchor_age"]}
    if set(demographics) != ids:
        raise ValueError("Missing cohort demographics")
    admissions = defaultdict(dict)
    for row in csv_rows(admissions_file, ["subject_id", "hadm_id", "admittime", "dischtime"]):
        pid, hadm = row["subject_id"], row["hadm_id"]
        if pid in ids:
            if hadm in admissions[pid] or not hadm.isdigit():
                raise ValueError("Invalid or duplicate admission ID")
            admissions[pid][hadm] = tuple(
                datetime.fromisoformat(row[k]) for k in ("admittime", "dischtime")
            )
    mapping = load_mapping(mapping_path)
    eligible, medications, pairs = defaultdict(set), defaultdict(set), defaultdict(dict)
    raw_count, eligible_count, coverage = Counter(), Counter(), Counter()
    for row in csv_rows(rx_file, ["subject_id", "hadm_id", "drug", "ndc"]):
        pid, hadm, name, ndc = (row[k] for k in ("subject_id", "hadm_id", "drug", "ndc"))
        if pid not in ids:
            continue
        key = pid, hadm
        raw_count[key] += 1
        if not hadm or not name or not ndc or ndc == "0":
            coverage["excluded_rows"] += 1
            continue
        if hadm not in admissions[pid]:
            raise ValueError("Prescription references an unknown admission")
        eligible[pid].add(hadm)
        eligible_count[key] += 1
        normalized, ndc_status = normalize_ndc11(ndc)
        status, selected = mapping.get(
            (normalized, normalize_name(name)),
            ("normalization_" + ndc_status if normalized is None else "pair_missing", []),
        )
        coverage[status] += 1
        medications[key].update(selected)
        pair = pairs[key].setdefault(
            (name, ndc),
            {
                "name": name,
                "ndc": ndc,
                "ndc11": normalized,
                "mapping_status": status,
                "drugbank_ids": selected,
                "occurrences": 0,
            },
        )
        pair["occurrences"] += 1
    codes, titles = {}, {}
    for channel, code_file, dictionary in zip(
        ("diagnosis", "procedure"), code_files[:2], code_files[2:]
    ):
        values = defaultdict(set)
        for row in csv_rows(code_file, ["subject_id", "hadm_id", "icd_code", "icd_version"]):
            pid, hadm = row["subject_id"], row["hadm_id"]
            if pid in ids and hadm in admissions[pid] and row["icd_code"].strip():
                values[(pid, hadm)].add(f"ICD{row['icd_version']}:{row['icd_code'].strip()}")
        codes[channel] = values
        titles[channel] = {
            f"ICD{r['icd_version']}:{r['icd_code'].strip()}": r["long_title"]
            for r in csv_rows(dictionary, ["icd_code", "icd_version", "long_title"])
        }
    result = {}
    for split, patient_ids in splits.items():
        rows = []
        for pid in patient_ids:
            timeline = select_timeline(admissions[pid], eligible[pid])
            target = timeline[-1]
            if not medications[(pid, target)]:
                raise ValueError(
                    "Latest eligible target has no mapped drugs; use the frozen replacement cohort, never backtrack"
                )
            visits = []
            for hadm in timeline:
                a, d = admissions[pid][hadm]
                visit = {
                    "hadm_id": hadm,
                    "admittime": a.isoformat(),
                    "dischtime": d.isoformat(),
                    "is_target": hadm == target,
                    "invalid_duration": d < a,
                    "drugbank_ids": sorted(medications[(pid, hadm)]),
                    "raw_prescription_rows": raw_count[(pid, hadm)],
                    "eligible_prescription_rows": eligible_count[(pid, hadm)],
                    "prescription_pairs": sorted(
                        pairs[(pid, hadm)].values(), key=lambda p: (p["name"], p["ndc"])
                    ),
                }
                for channel, title_key in (("diagnosis", "diagnoses"), ("procedure", "procedures")):
                    tokens = sorted(codes[channel][(pid, hadm)])
                    visit[channel + "_codes"] = tokens
                    visit[title_key] = [
                        titles[channel].get(token, f"[{token}]") for token in tokens
                    ]
                visits.append(visit)
            last = visits[-1]
            patient = dict(
                id=pid,
                split=split,
                **demographics[pid],
                visits=visits,
                target_policy="latest_eligible_prescription",
                target_hadm_id=target,
                target_admittime=last["admittime"],
                history_hadm_ids=timeline[:-1],
                target_drugbank_ids=last["drugbank_ids"],
                target_is_empty=False,
                medicine=medicine_entries(visits[-1:]),
                medicine_history=medicine_entries(visits[:-1]),
            )
            for key in ("diagnosis_codes", "procedure_codes", "diagnoses", "procedures"):
                patient[key] = last[key]
            for key in ("diagnoses", "procedures"):
                patient["antecedent_" + key] = sorted({t for v in visits[:-1] for t in v[key]})
            rows.append(patient)
        result[split] = rows
    return result, sources + [mapping_path], dict(coverage)
