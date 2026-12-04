"""Adapters preserve architecture and native decision rules; targets stay outside inference."""

import numpy as np
import torch

from .support import mask_target

CONFIGS = {
    "retain": {
        "lr": 2e-4,
        "max_epochs": 40,
        "patience": None,
        "embedding": 64,
        "native": "sigmoid>=.5",
        "cold_start": "empty history sentinel; no patient excluded",
    },
    "leap": {
        "lr": 2e-4,
        "max_epochs": 30,
        "patience": None,
        "embedding": 128,
        "max_len": 20,
        "native": "released sequence_output_process",
    },
    "dmnc": {
        "lr": 5e-4,
        "max_epochs": 30,
        "patience": None,
        "embedding": 64,
        "max_len": 20,
        "native": "released sequence_output_process",
        "evaluation_controller_initialization": "native stochastic Xavier; exact replay restores exported RNG state",
    },
    "gamenet": {
        "lr": 2e-4,
        "max_epochs": 40,
        "patience": None,
        "embedding": 64,
        "native": "sigmoid>=.5",
        "target_ddi": 0.05,
    },
    "safedrug": {
        "lr": 5e-4,
        "max_epochs": 50,
        "patience": None,
        "embedding": 64,
        "native": "sigmoid>=.5",
        "target_ddi": 0.06,
        "kp": 0.05,
    },
    "drugdoctor": {
        "lr": 5e-4,
        "max_epochs": 200,
        "patience": 10,
        "embedding": 888,
        "native": "sigmoid>=.5",
        "batch_size": 16,
        "kgloss_alpha": 0.5,
        "refit": False,
        "gradient_clip_norm": None,
    },
    "smr": {
        "lr": 1.0,
        "max_epochs": 40,
        "patience": None,
        "embedding": 128,
        "relation_dim": 64,
        "batch_size": 512,
        "negatives": 5,
        "gamma": 1e-5,
        "native": "released safe greedy top5; no sigmoid conversion",
        "top_k": 5,
    },
    "tracedr": {
        "lr": 1e-5,
        "max_epochs": 5,
        "patience": None,
        "embedding": 768,
        "layers": 3,
        "batch_size": 1,
        "weight_decay": 0.01,
        "native": "released drug node ranking top14; BM25 top50, history first; 100 entities/50 evidences",
        "top_k": 14,
    },
}


def sequence_decisions(output):
    # Exact set logic of released sequence_output_process, including EOS/SOS.
    result = []
    for row in np.argsort(output, axis=-1)[:, ::-1]:
        for token in row:
            if token >= 888:
                return result
            if int(token) not in result:
                result.append(int(token))
                break
    return result


def detach(value):
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, (tuple, list)):
        return type(value)(detach(v) for v in value)
    if isinstance(value, dict):
        return {k: detach(v) for k, v in value.items()}
    return value


class Clinical:
    def __init__(self, name, device, ehr, dataset):
        self.dataset = dataset
        from .networks.clinical import DMNC, Leap, Retain

        self.name, self.device, self.config = name, device, CONFIGS[name].copy()
        vocab = dataset.vocabulary
        self.sizes = (len(vocab["diagnosis"]), len(vocab["procedure"]), 888)
        self.ddi = torch.as_tensor(dataset.ddi, dtype=torch.float32, device=device)
        if name in ["retain", "leap", "dmnc"]:
            cls = {"retain": Retain, "leap": Leap, "dmnc": DMNC}[name]
            self.model = cls(self.sizes, device=device).to(device)
        elif name == "gamenet":
            from .networks.gamenet import GAMENet

            self.model = GAMENet(
                self.sizes, ehr, self.ddi.cpu().numpy(), emb_dim=64, device=device
            ).to(device)
        elif name == "safedrug":
            from .networks.molecular import safedrug_assets
            from .networks.safedrug import SafeDrugModel

            mask, graphs, fingerprints, projection = safedrug_assets(self.dataset.root, device)
            self.model = SafeDrugModel(
                self.sizes,
                self.ddi.cpu().numpy(),
                mask,
                graphs,
                fingerprints,
                projection,
                emb_dim=64,
                device=device,
            ).to(device)
        elif name == "drugdoctor":
            from .networks.drugdoctor import DrugDoctor
            from .networks.molecular import drugdoctor_graphs

            self.model = DrugDoctor(
                self.sizes,
                self.ddi.cpu().numpy(),
                drugdoctor_graphs(self.dataset.root, device),
                self.config,
                device,
            ).to(device)
        else:
            raise ValueError(name)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config["lr"])
        self.kind = (
            "independent_sigmoid_probability"
            if name not in ["leap", "dmnc"]
            else "mean_autoregressive_softmax_ranking_score"
        )

    def retain_input(self, patient):
        # RETAIN in supplied source predicts from completed history only. Explicit
        # sentinel extends its domain to cold starts, rather than dropping patients.
        return patient[:-1] or [[[1], [1], []]]

    def drugdoctor_inputs(self, patients):
        return [
            [
                [
                    torch.as_tensor(v[0], dtype=torch.long, device=self.device),
                    torch.as_tensor(v[1], dtype=torch.long, device=self.device),
                    v[2],
                ]
                for v in mask_target(p)
            ]
            for p in patients
        ]

    @torch.no_grad()
    def predict(self, patients):
        self.model.eval()
        scores = []
        recommended = np.zeros((len(patients), 888), bool)
        if self.name == "drugdoctor":
            for offset in range(0, len(patients), 16):
                z = self.model.forward_batch(self.drugdoctor_inputs(patients[offset : offset + 16]))
                scores.append(torch.sigmoid(z).cpu().numpy())
            values = np.concatenate(scores)
            return values, np.ones_like(recommended), values >= 0.5
        for index, patient in enumerate(patients):
            if self.name in ["leap", "dmnc"]:
                if self.name == "leap":
                    z = self.model([patient[-1][0], patient[-1][1], []], max_len=20)
                else:
                    states = (None, None, None)
                    for visit in mask_target(patient):
                        z, *state = self.model(visit, *states, max_len=20)
                        states = tuple(state)
                values = z.cpu().numpy()
                recommended[index, sequence_decisions(values)] = True
                scores.append(values[:, :888].mean(0))
            else:
                inputs = (
                    self.retain_input(patient) if self.name == "retain" else mask_target(patient)
                )
                z = self.model(inputs)
                scores.append(torch.sigmoid(z).cpu().numpy()[0])
        values = np.asarray(scores)
        if self.name not in ["leap", "dmnc"]:
            recommended = values >= 0.5
        return values, np.ones_like(recommended), recommended


def icd_entities(tokens):
    nodes, links = set(tokens), set()
    for token in tokens:
        parts = token.split("::")
        if len(parts) != 3 or not parts[0].startswith("DX"):
            continue
        prefix, version, code = parts
        chain = [f"{prefix}::{version}::{code[:i]}" for i in range(3, len(code) + 1)]
        nodes.update(chain)
        links.update((child, parent) for parent, child in zip(chain[:-1], chain[1:]))
    ordered = list(tokens) + sorted(nodes - set(tokens))
    mapping = {v: i for i, v in enumerate(ordered)}
    return ordered, [(mapping[a], 0, mapping[b]) for a, b in sorted(links)]


class SMR:
    def __init__(self, device, training_patients, ehr, dataset):
        name = "smr"
        self.dataset = dataset
        from .networks.smr import SMRModel

        self.name, self.device, self.config = name, device, CONFIGS[name].copy()
        tokens = dataset.vocabulary["diagnosis"]
        entities, hierarchy = icd_entities(tokens)
        self.offset = len(entities)
        ddi = dataset.ddi
        triples = hierarchy[:]
        for relation, graph in [(1, ehr), (2, ddi)]:
            triples.extend(
                (self.offset + int(a), relation, self.offset + int(b))
                for a, b in zip(*np.where(graph > 0))
                if a != b
            )
        gpm, gpd = [], []
        for i, p in enumerate(training_patients):
            gpm.extend((i, self.offset + m) for m in sorted({m for v in p for m in v[2]}))
            gpd.extend((i, d) for d in sorted({d for v in p for d in v[0]}))
        self.tables = [
            torch.as_tensor(v, dtype=torch.long, device=device) for v in [triples, gpm, gpd]
        ]
        self.model = SMRModel(
            self.offset + 888, 3, len(training_patients), ent_dim=128, rel_dim=64, margin_bias=1.0
        ).to(device)
        self.optimizer = torch.optim.ASGD(self.model.parameters(), lr=1.0)
        self.distributions = []
        for table, low, count in [
            (self.tables[1], self.offset, 888),
            (self.tables[2], 0, self.offset),
        ]:
            weights = torch.bincount(table[:, 1] - low, minlength=count).float().pow(0.75)
            self.distributions.append(weights / weights.sum())
        self.kind = "raw_smr_patient_drug_dot_product"

    @torch.no_grad()
    def predict(self, patients):
        self.model.eval()
        medicines = self.model.ent_emb.weight[self.offset : self.offset + 888]
        projection = self.model.proj.weight[2].view(128, 64)
        interaction = projection @ self.model.rel_emb.weight[2]
        scores, recommended = [], np.zeros((len(patients), 888), bool)
        for row, p in enumerate(patients):
            diagnoses = [d for v in p for d in v[0]]
            indices = torch.as_tensor(diagnoses, device=self.device)
            weights = torch.exp(
                -torch.arange(1, len(indices) + 1, device=self.device, dtype=torch.float32)
            )
            patient = (self.model.ent_emb(indices) * weights[:, None]).sum(0)
            base = medicines @ patient
            penalty = torch.zeros_like(base)
            chosen = torch.zeros(888, dtype=torch.bool, device=self.device)
            for _ in range(5):
                index = int((base - penalty).masked_fill(chosen, -torch.inf).argmax())
                chosen[index] = True
                penalty += torch.norm(medicines + interaction - medicines[index], dim=1)
            recommended[row] = chosen.cpu().numpy()
            scores.append(base.cpu().numpy())
        return np.asarray(scores), np.ones_like(recommended), recommended
