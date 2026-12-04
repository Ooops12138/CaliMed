"""Native training loops, transcribed against archived TMR entry points.

Only frozen-data adaptation and transparent numerical monitoring are shared.
"""

import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .adapters import SMR, Clinical, detach
from .support import heartbeat, mask_target, targets


def list_collate(rows):
    return rows


class NativeClinical(Clinical):
    def __init__(self, name, device, ehr, dataset):
        super().__init__(name, device, ehr, dataset)
        self.loader_generator = torch.Generator().manual_seed(13)

    def epoch(self, patients, epoch):
        self.model.train()
        started = time.monotonic()
        losses, updates, samples, skipped, maximum = [], 0, 0, 0, 0.0

        def update(loss):
            nonlocal updates
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"{self.name}: nonfinite native loss")
            self.optimizer.zero_grad()
            loss.backward(retain_graph=self.name in ["retain", "leap", "safedrug"])
            self.optimizer.step()
            updates += 1
            losses.append(float(loss.detach()))

        def progress(done):
            heartbeat(
                epoch=epoch,
                patients_done=done,
                patients_total=len(patients),
                optimizer_steps=updates,
                samples=samples,
                last_loss=losses[-1] if losses else 0.0,
                seconds=time.monotonic() - started,
            )

        if self.name == "drugdoctor":
            sequences = [p[: i + 1] for p in patients for i, v in enumerate(p) if v[2]]
            loader = DataLoader(
                sequences,
                batch_size=16,
                shuffle=True,
                generator=self.loader_generator,
                collate_fn=list_collate,
            )
            for batch in loader:
                z, penalty = self.model.forward_batch(self.drugdoctor_inputs(batch))
                if not bool(torch.isfinite(z).all()):
                    raise FloatingPointError("DrugDoctor nonfinite native logits")
                maximum = max(maximum, float(z.detach().abs().max()))
                # Native Adam5e-4, no gradient clipping and no finite-scale gate.
                update(F.binary_cross_entropy_with_logits(z, targets(batch, self.device)) + penalty)
                samples += len(batch)
                if updates == 1 or updates % 50 == 0 or updates == len(loader):
                    heartbeat(
                        epoch=epoch,
                        batches=updates,
                        batches_total=len(loader),
                        samples=samples,
                        last_loss=losses[-1],
                        logit_abs_max=maximum,
                        seconds=time.monotonic() - started,
                    )
        else:
            for offset, patient in enumerate(patients):
                if self.name == "retain":
                    if len(patient) < 2:
                        skipped += 1
                        continue
                    patient_loss = 0.0
                    for i in range(1, len(patient)):
                        z = self.model(patient[:i])
                        patient_loss = patient_loss + F.binary_cross_entropy_with_logits(
                            z, targets([patient[: i + 1]], self.device)
                        )
                        samples += 1
                    update(patient_loss)
                else:
                    states = (None, None, None)
                    for i, visit in enumerate(patient):
                        if self.name in ["gamenet", "safedrug"] and not visit[2]:
                            skipped += 1
                            continue
                        prefix = patient[: i + 1]
                        if self.name == "leap":
                            z = self.model(visit, max_len=20)
                            loss = F.cross_entropy(
                                z, torch.as_tensor(visit[2] + [889], device=self.device)
                            )
                        elif self.name == "dmnc":
                            z, *new_states = self.model(visit, *states, max_len=20)
                            loss = F.cross_entropy(
                                z, torch.as_tensor(visit[2] + [889], device=self.device)
                            )
                        else:
                            z, negative = self.model(mask_target(prefix))
                            label = targets([prefix], self.device)
                            margin_labels = torch.full(
                                (1, 888), -1, dtype=torch.long, device=self.device
                            )
                            margin_labels[0, : len(visit[2])] = torch.as_tensor(
                                visit[2], device=self.device
                            )
                            bce = F.binary_cross_entropy_with_logits(z, label)
                            margin = F.multilabel_margin_loss(torch.sigmoid(z), margin_labels)
                            # Same >=.5 decision and unordered-pair DDI controller.
                            rec = (torch.sigmoid(z.detach())[0] >= 0.5).float()
                            n = rec.sum()
                            rate = float(rec @ self.ddi @ rec / (n * (n - 1)).clamp_min(1))
                            if self.name == "gamenet":
                                loss = 0.9 * bce + 0.01 * margin
                                if rate > 0.05 and np.random.rand() < math.exp(
                                    (0.05 - rate) / (0.5 * 0.85 ** (epoch - 1))
                                ):
                                    loss = negative
                            else:
                                prediction = 0.95 * bce + 0.05 * margin
                                beta = min(0.0, 1 + (0.06 - rate) / 0.05)
                                loss = (
                                    prediction
                                    if rate <= 0.06
                                    else beta * prediction + (1 - beta) * negative
                                )
                        update(loss)
                        if self.name == "dmnc":
                            states = tuple(detach(v) for v in new_states)
                        samples += 1
                if offset == 0 or (offset + 1) % 200 == 0 or offset + 1 == len(patients):
                    progress(offset + 1)
        return {
            "mean_loss": float(np.mean(losses)),
            "optimizer_steps": updates,
            "training_visits": samples,
            "skipped_native": skipped,
            "gradient_clipped_steps": 0,
            "seconds": time.monotonic() - started,
            "update_unit": "patient"
            if self.name == "retain"
            else "batch16"
            if self.name == "drugdoctor"
            else "visit",
            "sample_order": "torch DataLoader shuffle, persistent seed13 generator"
            if self.name == "drugdoctor"
            else "fixed frozen rec_fit order",
        }


class NativeSMR(SMR):
    def epoch(self, patients, epoch):
        self.model.train()
        steps = math.ceil(max(len(t) for t in self.tables) / 512)
        losses = []
        started = time.monotonic()
        kg, gpm, gpd = self.tables
        for step in range(steps):
            triples = kg[torch.randint(len(kg), (512,), device=self.device)]
            h, r, t = triples.T
            hn, tn = torch.empty_like(h), torch.empty_like(t)
            # Restore relation-specific integer draws and their original order.
            for relation in range(3):
                mask = r == relation
                count = int(mask.sum())
                if not count:
                    continue
                low, high = (0, self.offset) if relation == 0 else (self.offset, self.offset + 888)
                hn[mask] = torch.randint(low, high, (count,), device=self.device)
                tn[mask] = torch.randint(low, high, (count,), device=self.device)
            rn = (r + torch.randint(1, 3, (512,), device=self.device)) % 3
            loss = self.model.transr_loss(h, r, t, hn, tn, rn)
            for table, distribution, offset in [
                (gpm, self.distributions[0], self.offset),
                (gpd, self.distributions[1], 0),
            ]:
                graph = table[torch.randint(len(table), (512,), device=self.device)]
                negative = (
                    torch.multinomial(distribution, 512 * 5, replacement=True).view(512, 5) + offset
                )
                loss = loss + self.model.line_loss(
                    graph[:, 0], graph[:, 1], negative, src_is_patient=True
                )
            loss = loss + 1e-5 * self.model.regularizer()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("SMR nonfinite native loss")
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.detach()))
            if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
                heartbeat(
                    epoch=epoch,
                    batches=step + 1,
                    batches_total=steps,
                    last_loss=losses[-1],
                    seconds=time.monotonic() - started,
                )
        return {
            "mean_loss": float(np.mean(losses)),
            "optimizer_steps": steps,
            "seconds": time.monotonic() - started,
            "sample_order": "native kg -> type-correct negatives -> gpm -> negatives -> gpd -> negatives",
        }


def native_selection(name, patients, scores, valid, recommended):
    if name == "tracedr":
        hits = []
        for patient, row, mask in zip(patients, scores, valid):
            candidates = np.flatnonzero(mask)
            winner = int(candidates[np.argmax(row[candidates])]) if len(candidates) else -1
            hits.append(winner in patient[-1][2])
        return "p_at_1", float(np.mean(hits))
    labels = np.zeros_like(recommended)
    for i, p in enumerate(patients):
        labels[i, p[-1][2]] = True
    intersection = (labels & recommended).sum(1)
    union = (labels | recommended).sum(1)
    return "jaccard", float(np.mean(intersection / union))


def capture_rng():
    return {
        "cpu": torch.get_rng_state().tolist(),
        "cuda": [s.tolist() for s in torch.cuda.get_rng_state_all()],
    }


def restore_rng(state):
    torch.set_rng_state(torch.tensor(state["cpu"], dtype=torch.uint8))
    if torch.cuda.is_available():
        for index, value in enumerate(state["cuda"][: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(torch.tensor(value, dtype=torch.uint8), index)
