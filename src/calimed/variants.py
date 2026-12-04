"""Only the active rows of the paper recommendation and calibration ablations."""

REC_VARIANTS = (
    "rec_main",
    "rec_no_patient",
    "rec_no_candidate",
    "rec_no_history",
    "rec_no_graph",
    "rec_no_edge_attr",
    "rec_no_ddi_edges",
    "rec_no_occ_edges",
    "rec_no_ddi_loss",
)
CAL_VARIANTS = (
    "cal_main",
    "cal_no_history",
    "cal_no_occ",
    "cal_no_ddi",
    "cal_no_graph",
    "cal_no_temperature",
    "cal_no_shift",
    "cal_no_soft_ece",
    "cal_no_nll",
)


def require_variant(name, allowed):
    if name not in allowed:
        raise ValueError(f"Unknown model variant {name!r}; choose from {', '.join(allowed)}")
    return name
