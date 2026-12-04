"""Text templates used by the frozen chrono888 CE and embedding pipeline."""


def diagnosis_text(record):
    values = record.get("diagnoses", [])
    if not isinstance(values, list):
        raise ValueError("Expected separate diagnosis titles")
    return (
        ", ".join(str(x).strip().lower() for x in values if str(x).strip()) or "unknown diagnosis"
    )


def patient_text(record):
    return (
        f"age: {record.get('age', 'unknown')}, sex: {record.get('gender', 'unknown')}, "
        f"diagnoses: {diagnosis_text(record)}"
    )


def drug_text(record):
    values = record.get("indication_text") or record.get("indication") or []
    if isinstance(values, str):
        values = [values]
    return f"{record['drugbank_id']} {record.get('name', '')} " + " ".join(map(str, values))
