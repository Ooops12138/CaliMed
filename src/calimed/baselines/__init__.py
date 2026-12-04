"""Recommendation and calibration baseline registry."""

RECOMMENDERS = (
    "retain",
    "leap",
    "dmnc",
    "gamenet",
    "safedrug",
    "drugdoctor",
    "smr",
    "tracedr",
    "vita",
    "molerec",
)
CALIBRATORS = ("uncal", "ts", "vs", "ets", "ps", "ir", "fw", "um", "arc", "cagcn")
