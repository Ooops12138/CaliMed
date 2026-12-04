"""Strict pair normalization; source and hash recorded in input manifests."""

import re
import unicodedata


def normalize_name(value: object) -> str:
    """Normalize a drug name without fuzzy or pharmacological inference."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    if not text or text in {"nan", "none", "<na>"}:
        return ""
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def normalize_ndc11(value: object) -> tuple[str | None, str]:
    """Return an FDA-style 11-digit NDC when the segment layout is known.

    Unhyphenated 10-digit codes are deliberately rejected because their missing
    segment cannot be inferred safely. MIMIC-IV prescriptions normally store the
    already normalized 11-digit representation.
    """
    if value is None:
        return None, "missing"
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "<na>"}:
        return None, "missing"
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if set(text) <= {"0", "-"}:
        return None, "zero"

    if "-" in text:
        parts = text.split("-")
        if len(parts) != 3 or any(not part.isdigit() for part in parts):
            return None, "invalid_hyphenated"
        lengths = tuple(map(len, parts))
        if lengths == (5, 4, 2):
            return "".join(parts), "already_11_segmented"
        if lengths == (4, 4, 2):
            return "0" + "".join(parts), "converted_4_4_2"
        if lengths == (5, 3, 2):
            return parts[0] + "0" + parts[1] + parts[2], "converted_5_3_2"
        if lengths == (5, 4, 1):
            return parts[0] + parts[1] + "0" + parts[2], "converted_5_4_1"
        return None, "unsupported_segments"

    if not text.isdigit():
        return None, "non_numeric"
    if len(text) == 11:
        return text, "already_11"
    if len(text) == 10:
        return None, "ambiguous_unhyphenated_10"
    return None, f"unsupported_length_{len(text)}"
