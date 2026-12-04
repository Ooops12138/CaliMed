"""Official MoleRec network and native per-visit optimization."""

import math
import time
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F

from ...io import read_json
from .support import heartbeat, mask_target


class MissingAwareAggregation(torch.nn.Module):
    """An absent frozen structure contributes zero, without a fictitious molecule."""

    def __init__(self, native):
        super().__init__()
        self.native = native

    def forward(self, main_feat, other_feat, fix_feat, mask=None):
        output = self.native(main_feat, other_feat, fix_feat, mask=mask)
        return output * (~mask.all(dim=1)).to(output.dtype).unsqueeze(1)


class MoleRec:
    kind = "independent_sigmoid_probability"

    def __init__(self, device, ddi, dataset):
        self.dataset = dataset
        from .networks.molerec import MoleRecModel
        from .networks.molerec.gnn import graph_batch_from_smile

        self.device = torch.device(device)
        self.config = {"max_epochs": 50, "lr": 0.0005, "patience": None}
        vocab = dataset.vocabulary
        self.voc_size = (len(vocab["diagnosis"]), len(vocab["procedure"]), 888)
        molecules = read_json(dataset.root / "molecules.json")
        smiles, owners = [], []
        for index, drug in enumerate(vocab["drug_ids"]):
            for smile in molecules[drug]:
                smiles.append(smile)
                owners.append(index)
        projection = np.zeros((888, len(smiles)), np.float32)
        for column, row in enumerate(owners):
            projection[row, column] = 1.0 / len(molecules[vocab["drug_ids"][row]])
        with np.load(dataset.root / "substructures.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["drug_ids"], vocab["drug_ids"])
            mask = arrays["mask"].copy()
        np.testing.assert_array_equal(projection.sum(1) > 0, mask.sum(1) > 0)
        fragments = read_json(dataset.root / "fragments.json")
        assert len(fragments) == mask.shape[1] == 1108
        self.drug_data = {
            "substruct_data": {"batched_data": graph_batch_from_smile(fragments).to(self.device)},
            "mol_data": {"batched_data": graph_batch_from_smile(smiles).to(self.device)},
            "ddi_mask_H": torch.as_tensor(mask, device=self.device),
            "tensor_ddi_adj": torch.as_tensor(ddi, device=self.device),
            "average_projection": torch.as_tensor(projection, device=self.device),
        }
        parameters = {
            "num_layer": 4,
            "emb_dim": 64,
            "graph_pooling": "mean",
            "drop_ratio": 0.7,
            "gnn_type": "gin",
            "virtual_node": False,
        }
        self.model = MoleRecModel(
            global_para=parameters,
            substruct_para=parameters,
            emb_dim=64,
            global_dim=64,
            substruct_dim=64,
            substruct_num=1108,
            voc_size=self.voc_size,
            use_embedding=False,
            device=self.device,
            dropout=0.7,
        ).to(self.device)
        self.model.aggregator = MissingAwareAggregation(self.model.aggregator)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.0005)
        self.ddi = ddi
        self.missing = np.flatnonzero(projection.sum(1) == 0)

    def loss(self, patient):
        output, negative = self.model(patient_data=mask_target(patient), **self.drug_data)
        target = torch.zeros((1, 888), device=self.device)
        target[:, patient[-1][2]] = 1
        margin = torch.full((1, 888), -1, dtype=torch.long, device=self.device)
        margin[0, : len(patient[-1][2])] = torch.as_tensor(patient[-1][2], device=self.device)
        prediction = 0.95 * F.binary_cross_entropy_with_logits(
            output, target
        ) + 0.05 * F.multilabel_margin_loss(torch.sigmoid(output), margin)
        selected = np.flatnonzero(torch.sigmoid(output).detach().cpu().numpy()[0] >= 0.5)
        count = len(selected) * (len(selected) - 1) // 2
        rate = np.triu(self.ddi[np.ix_(selected, selected)], 1).sum() / max(1, count)
        if rate <= 0.06:
            return prediction
        beta = min(math.exp(2.5 * (1 - rate / 0.06)), 1.0)
        return beta * prediction + (1 - beta) * negative

    def epoch(self, patients, epoch):
        self.model.train()
        started, total, updates = time.monotonic(), 0.0, 0
        for offset, patient in enumerate(patients):
            for index in range(len(patient)):
                loss = self.loss(patient[: index + 1])
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("MoleRec nonfinite native loss")
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                updates += 1
                total += float(loss.detach())
            if offset == 0 or (offset + 1) % 50 == 0 or offset + 1 == len(patients):
                heartbeat(
                    epoch=epoch,
                    patients_done=offset + 1,
                    patients_total=len(patients),
                    optimizer_steps=updates,
                    last_loss=float(loss.detach()),
                    seconds=time.monotonic() - started,
                )
        return {
            "loss": total / updates,
            "optimizer_steps": updates,
            "seconds": time.monotonic() - started,
            "order": "frozen patient/visit order; no shuffle",
            "gradient_clipping": False,
        }

    @contextmanager
    def inference_graph_cache(self, enabled):
        """Only immutable eval-mode graph forwards are reused, never training."""
        if not enabled:
            yield
            return
        originals = []
        try:
            for encoder, argument in [
                (self.model.global_encoder, self.drug_data["mol_data"]),
                (self.model.substruct_encoder, self.drug_data["substruct_data"]),
            ]:
                assert not encoder.training
                original = encoder.forward
                value = original(**argument)
                originals.append((encoder, original))
                encoder.forward = lambda *args, _value=value, **kwargs: _value
            yield
        finally:
            for encoder, original in originals:
                encoder.forward = original

    @torch.no_grad()
    def predict(self, patients, cached=True):
        self.model.eval()
        scores = []
        with self.inference_graph_cache(cached):
            for patient in patients:
                output, _ = self.model(patient_data=mask_target(patient), **self.drug_data)
                scores.append(torch.sigmoid(output)[0].cpu().numpy())
        scores = np.asarray(scores, np.float32)
        return scores, np.ones_like(scores, dtype=bool), scores >= 0.5
