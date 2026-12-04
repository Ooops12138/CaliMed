"""Shared label isolation and lightweight training progress."""

import copy
import json

import torch


def mask_target(patient):
    result = copy.deepcopy(patient)
    result[-1][2] = []
    return result


def targets(patients, device):
    labels = torch.zeros((len(patients), 888), device=device)
    for row, patient in enumerate(patients):
        labels[row, patient[-1][2]] = 1
    return labels


def heartbeat(**values):
    print(json.dumps(values, allow_nan=False), flush=True)
