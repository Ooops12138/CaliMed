"""Deterministic external-chemistry conversion; no patient data or targets."""

import json
from collections import defaultdict

import numpy as np
import torch


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def safedrug_assets(inputs, device):
    from rdkit import Chem

    vocabulary = read_json(inputs / "vocabulary.json")
    molecules = read_json(inputs / "molecules.json")
    atoms, bonds, fingerprints, edges = [defaultdict() for _ in range(4)]

    def index(table, key):
        if key not in table:
            table[key] = len(table)
        return table[key]

    graphs, counts = [], []
    for drug in vocabulary["drug_ids"]:
        counts.append(len(molecules[drug]))
        for smiles in molecules[drug]:
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            nodes = [
                index(atoms, (a.GetSymbol(), "aromatic") if a.GetIsAromatic() else a.GetSymbol())
                for a in mol.GetAtoms()
            ]
            adjacency = defaultdict(list)
            for bond in mol.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                kind = index(bonds, str(bond.GetBondType()))
                adjacency[i].append((j, kind))
                adjacency[j].append((i, kind))
            if len(nodes) == 1:
                nodes = [index(fingerprints, nodes[0])]
            else:
                for _ in range(2):
                    # Preserve atom order, including isolated atoms. The archived
                    # dict iteration could assign a fingerprint to the wrong atom.
                    updated = [
                        index(
                            fingerprints,
                            (nodes[i], tuple(sorted((nodes[j], e) for j, e in adjacency[i]))),
                        )
                        for i in range(len(nodes))
                    ]
                    next_edges = defaultdict(list)
                    for i in range(len(nodes)):
                        for j, e in adjacency[i]:
                            kind = index(edges, (tuple(sorted((nodes[i], nodes[j]))), e))
                            next_edges[i].append((j, kind))
                    nodes, adjacency = updated, next_edges
            graphs.append(
                (
                    torch.tensor(nodes, dtype=torch.long, device=device),
                    torch.tensor(Chem.GetAdjacencyMatrix(mol), dtype=torch.float32, device=device),
                    len(nodes),
                )
            )
    projection = torch.zeros((len(vocabulary["drug_ids"]), len(graphs)), device=device)
    offset = 0
    for i, count in enumerate(counts):
        if count:
            projection[i, offset : offset + count] = 1 / count
        offset += count
    with np.load(inputs / "substructures.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["drug_ids"], vocabulary["drug_ids"])
        mask = arrays["mask"].copy()
    return mask, graphs, len(fingerprints), projection


def drugdoctor_graphs(inputs, device):
    from ogb.utils import smiles2graph
    from torch_geometric.data import Batch, Data

    structures = read_json(inputs / "fragments.json")
    graphs = []
    for smiles in structures:
        graph = smiles2graph(smiles)
        if graph is None or graph["num_nodes"] < 1:
            raise ValueError(f"Invalid frozen fragment: {smiles}")
        graphs.append(
            Data(
                x=torch.as_tensor(graph["node_feat"], dtype=torch.long),
                edge_index=torch.as_tensor(graph["edge_index"], dtype=torch.long),
                edge_attr=torch.as_tensor(graph["edge_feat"], dtype=torch.long),
            )
        )
    return Batch.from_data_list(graphs).to(device)
