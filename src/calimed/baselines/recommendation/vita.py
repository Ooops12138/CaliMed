"""VITA's original prefix training, greedy selection and beam test decoder."""

import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from .networks.vita import decoding
from .support import heartbeat, mask_target


class VITA:
    kind = "autoregressive_beam_path_score"

    def __init__(self, device, fit, ehr, ddi, dataset):
        self.dataset = dataset
        # The upstream implementation targets torch 1.8. Its finite -1e9 masks
        # must use the legacy attention path, including fully masked histories.
        torch.backends.mha.set_fastpath_enabled(False)
        from .networks.vita.data_loader_new import (
            pad_batch_v2_eval,
            pad_batch_v2_train,
            pad_batch_v2_val,
            pad_num_replace,
        )
        from .networks.vita.model import VITA as NativeVITA
        from .networks.vita.util import output_flatten, sequence_output_process

        self.device = torch.device(device)
        self.config = {"max_epochs": 100, "lr": 0.001, "patience": None}
        vocab = dataset.vocabulary
        self.voc_size = (len(vocab["diagnosis"]), len(vocab["procedure"]), 888)
        with np.load(dataset.root / "substructures.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays["drug_ids"], vocab["drug_ids"])
            mask = arrays["mask"].copy()
        self.model = NativeVITA(self.voc_size, ehr, ddi, mask, emb_dim=64, device=self.device).to(
            self.device
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.tokens = [889, self.voc_size[0] + 2, self.voc_size[1] + 2, 890, 888]
        self.args = SimpleNamespace(max_len=45, beam_size=4)
        self.frequency = np.zeros(888, dtype=np.int64)
        for patient in fit:
            if len(patient) >= 2:
                for visit in patient:
                    self.frequency[sorted(set(visit[2]))] += 1
        self.collators = {
            "train": pad_batch_v2_train,
            "selection": pad_batch_v2_val,
            "test": pad_batch_v2_eval,
        }
        self.pad_num_replace = pad_num_replace
        self.output_flatten = output_flatten
        self.sequence_output_process = sequence_output_process
        self.ddi = ddi
        self.functions = {
            name: getattr(decoding, name)
            for name in ["eval_recommend_batch", "test_recommend_batch"]
        }

    def ordered(self, patient, inference=False):
        source = mask_target(patient) if inference else patient
        # Native rare-first teacher-forcing order, computed from rec_fit only.
        return [
            [v[0][:], v[1][:], sorted(v[2], key=lambda item: self.frequency[item])] for v in source
        ]

    def batch(self, patient, mode):
        assert all(len(v[0]) <= 39 and len(v[1]) <= 32 for v in patient), (
            "Frozen code capacity exceeded; never truncate"
        )
        return self.collators[mode]([patient])

    def loss(self, patient):
        from torch.utils.data import DataLoader

        # Keep the original DataLoader iterator's RNG use, including shuffle=True.
        self.training_iterator = iter(
            DataLoader(
                [self.ordered(patient)],
                batch_size=16,
                collate_fn=self.collators["train"],
                shuffle=True,
                pin_memory=True,
            )
        )
        batch = next(self.training_iterator)
        diseases, procedures, medications, seq_length = batch[:4]
        diseases = self.pad_num_replace(diseases, -1, self.tokens[1]).to(self.device)
        procedures = self.pad_num_replace(procedures, -1, self.tokens[2]).to(self.device)
        remainder = [x.to(self.device) if torch.is_tensor(x) else x for x in batch[7:]]
        # Reorder tensor channels to match the native forward signature.
        dmask, pmask, mmask, dd, sd, ddm, sdm, dp, sp, dpm, spm = remainder
        dd = self.pad_num_replace(dd, -1, self.tokens[1])
        sd = self.pad_num_replace(sd, -1, self.tokens[1])
        dp = self.pad_num_replace(dp, -1, self.tokens[2])
        sp = self.pad_num_replace(sp, -1, self.tokens[2])
        medications = medications.to(self.device)
        logits, *_ = self.model(
            diseases,
            procedures,
            medications,
            dmask,
            pmask,
            mmask,
            seq_length,
            dd,
            sd,
            ddm,
            sdm,
            dp,
            sp,
            dpm,
            spm,
        )
        labels, prediction = self.output_flatten(
            medications, logits, seq_length, batch[6], 890, 889, self.device, max_len=45
        )
        return F.nll_loss(prediction, labels.long())

    def finish_native_batch(self):
        # RandomSampler's final draw occurs when the original for loop asks for
        # the next batch, after the optimizer step. Preserve that RNG ordering.
        try:
            next(self.training_iterator)
        except StopIteration:
            return
        raise AssertionError("Native VITA prefix unexpectedly yielded multiple batches")

    def epoch(self, patients, epoch):
        self.model.train()
        started, total, updates = time.monotonic(), 0.0, 0
        skipped = 0
        for offset, patient in enumerate(patients):
            if len(patient) < 2:
                skipped += 1
            for index in range(1, len(patient)):
                loss = self.loss(patient[: index + 1])
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("VITA nonfinite native loss")
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.finish_native_batch()
                updates += 1
                total += float(loss.detach())
            if offset == 0 or (offset + 1) % 50 == 0 or offset + 1 == len(patients):
                heartbeat(
                    epoch=epoch,
                    patients_done=offset + 1,
                    patients_total=len(patients),
                    optimizer_steps=updates,
                    mean_loss=total / max(1, updates),
                    skipped_native_singletons=skipped,
                    seconds=time.monotonic() - started,
                )
        return {
            "loss": total / updates,
            "optimizer_steps": updates,
            "seconds": time.monotonic() - started,
            "skipped_native_singletons": skipped,
            "order": "native frozen patients then prefixes 2..N",
            "native_single_item_dataloader_shuffle": True,
            "gradient_clipping": False,
        }

    @torch.no_grad()
    def predict(self, patients, selection=False):
        self.model.eval()
        scores = np.zeros((len(patients), 888), np.float32)
        recommended = np.zeros_like(scores, bool)
        mode = "selection" if selection else "test"
        from torch.utils.data import DataLoader

        for index, patient in enumerate(patients):
            loader = DataLoader(
                [self.ordered(patient, inference=True)],
                batch_size=1,
                collate_fn=self.collators[mode],
                shuffle=True,
                pin_memory=True,
            )
            iterator = iter(loader)
            batch = next(iterator)
            if selection:
                logits, *_ = self.functions["eval_recommend_batch"](
                    self.model, batch, self.device, self.tokens, self.args
                )
                final = logits[0, -1].cpu().numpy()
                output, _ = self.sequence_output_process(final, [888, 889])
                recommended[index, output] = True
                scores[index] = np.exp(final[:, :888]).mean(0)
            else:
                hypotheses, probabilities, *_ = self.functions["test_recommend_batch"](
                    self.model, batch, self.device, self.tokens, self.ddi, self.args
                )
                output, rows = [], []
                for drug, row in zip(hypotheses[-1], probabilities[-1]):
                    if drug in [888, 889]:
                        break
                    assert 0 <= drug < 888
                    output.append(drug)
                    rows.append(row[:888])
                recommended[index, output] = True
                if rows:
                    values = np.exp(np.asarray(rows))
                    # Native full-axis trajectory scores, with the original
                    # cohort-specific range(131) replaced by the fixed888 axis.
                    scores[index] = values.max(0)
                    for position, drug in enumerate(output):
                        scores[index, drug] = values[position, drug]
                else:
                    # EOS first: recommend nothing, retain genuine first-step scores.
                    scores[index] = np.exp(np.asarray(probabilities[-1][0][:888]))
            try:
                next(iterator)
            except StopIteration:
                pass
            else:
                raise AssertionError("VITA inference prefix unexpectedly yielded multiple batches")
        return scores, np.ones_like(recommended), recommended
