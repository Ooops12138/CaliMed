"""TS, VS, ETS, PS, IR, FW, UM, ARC and CaGCN from the TMR ARC reproduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-8


def clip_probs(probs: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    probs = clip_probs(probs)
    return np.log(probs / (1.0 - probs))


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    result = np.empty_like(x, dtype=float)
    positive = x >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)
    return result


def binary_cross_entropy(labels: np.ndarray, probs: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=float)
    probs = clip_probs(probs)
    return float(-(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)).mean())


def ensure_logits(probs: np.ndarray, logits: Optional[np.ndarray]) -> np.ndarray:
    if logits is not None:
        return np.asarray(logits, dtype=float)
    return probs_to_logits(probs)


@dataclass
class BaseCalibrator:
    name: str
    threshold: float = 0.5

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "BaseCalibrator":
        return self

    def predict(
        self,
        probs: np.ndarray,
        logits: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError


class UncalibratedCalibrator(BaseCalibrator):
    def __init__(self, threshold: float = 0.5):
        super().__init__(name="uncal", threshold=threshold)

    def predict(self, probs: np.ndarray, logits: Optional[np.ndarray] = None) -> np.ndarray:
        return np.asarray(probs, dtype=float)


class TemperatureScalingCalibrator(BaseCalibrator):
    def __init__(self, threshold: float = 0.5):
        super().__init__(name="ts", threshold=threshold)
        self.temperature = 1.0

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "TemperatureScalingCalibrator":
        logits = ensure_logits(cal_probs, cal_logits)
        labels = np.asarray(cal_labels, dtype=float)
        mask = np.asarray(cal_probs) >= self.threshold
        if not mask.any():
            self.temperature = 1.0
            return self

        def objective(log_temperature: np.ndarray) -> float:
            temperature = np.exp(log_temperature[0])
            probs = sigmoid(logits / max(temperature, EPS))
            return binary_cross_entropy(labels[mask], probs[mask])

        result = minimize(objective, x0=np.array([0.0]), method="L-BFGS-B")
        self.temperature = float(np.exp(result.x[0]))
        return self

    def predict(self, probs: np.ndarray, logits: Optional[np.ndarray] = None) -> np.ndarray:
        logits = ensure_logits(probs, logits)
        return sigmoid(logits / max(self.temperature, EPS))


class VectorScalingCalibrator(BaseCalibrator):
    def __init__(self, threshold: float = 0.5):
        super().__init__(name="vs", threshold=threshold)
        self.scale: Optional[np.ndarray] = None
        self.bias: Optional[np.ndarray] = None

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "VectorScalingCalibrator":
        logits = ensure_logits(cal_probs, cal_logits)
        labels = np.asarray(cal_labels, dtype=float)
        n_labels = logits.shape[1]
        mask = np.asarray(cal_probs) >= self.threshold
        if not mask.any():
            self.scale = np.ones(n_labels)
            self.bias = np.zeros(n_labels)
            return self

        def objective(params: np.ndarray) -> float:
            scale = params[:n_labels]
            bias = params[n_labels:]
            probs = sigmoid(logits * scale[None, :] + bias[None, :])
            return binary_cross_entropy(labels[mask], probs[mask])

        x0 = np.concatenate([np.ones(n_labels, dtype=float), np.zeros(n_labels, dtype=float)])
        bounds = [(1e-3, 1e3)] * n_labels + [(-50.0, 50.0)] * n_labels
        result = minimize(objective, x0=x0, method="L-BFGS-B", bounds=bounds)
        self.scale = result.x[:n_labels]
        self.bias = result.x[n_labels:]
        self.scale[~mask.any(axis=0)] = 1.0
        self.bias[~mask.any(axis=0)] = 0.0
        return self

    def predict(self, probs: np.ndarray, logits: Optional[np.ndarray] = None) -> np.ndarray:
        logits = ensure_logits(probs, logits)
        return sigmoid(logits * self.scale[None, :] + self.bias[None, :])


class PlattScalingCalibrator(BaseCalibrator):
    def __init__(self, threshold: float = 0.5):
        super().__init__(name="ps", threshold=threshold)
        self.models: List[object] = []

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "PlattScalingCalibrator":
        probs = clip_probs(cal_probs)
        labels = np.asarray(cal_labels, dtype=int)
        self.models = []
        for idx in range(probs.shape[1]):
            mask = np.asarray(cal_probs)[:, idx] >= self.threshold
            x = probs[mask, idx].reshape(-1, 1)
            y = labels[mask, idx]
            if y.size == 0:
                self.models.append(None)
                continue
            if np.unique(y).size < 2:
                self.models.append(float(y.mean()))
                continue
            model = LogisticRegression(solver="lbfgs", max_iter=1000)
            model.fit(x, y)
            self.models.append(model)
        return self

    def predict(self, probs: np.ndarray, logits: Optional[np.ndarray] = None) -> np.ndarray:
        probs = clip_probs(probs)
        calibrated = np.zeros_like(probs, dtype=float)
        for idx, model in enumerate(self.models):
            x = probs[:, idx].reshape(-1, 1)
            if model is None:
                calibrated[:, idx] = probs[:, idx]
            elif isinstance(model, float):
                calibrated[:, idx] = model
            else:
                calibrated[:, idx] = model.predict_proba(x)[:, 1]
        return clip_probs(calibrated)


class IsotonicRegressionCalibrator(BaseCalibrator):
    def __init__(self, threshold: float = 0.5):
        super().__init__(name="ir", threshold=threshold)
        self.models: List[object] = []

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "IsotonicRegressionCalibrator":
        probs = clip_probs(cal_probs)
        labels = np.asarray(cal_labels, dtype=int)
        self.models = []
        for idx in range(probs.shape[1]):
            mask = np.asarray(cal_probs)[:, idx] >= self.threshold
            x = probs[mask, idx]
            y = labels[mask, idx]
            if y.size == 0:
                self.models.append(None)
                continue
            if np.unique(y).size < 2:
                self.models.append(float(y.mean()))
                continue
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(x, y)
            self.models.append(model)
        return self

    def predict(self, probs: np.ndarray, logits: Optional[np.ndarray] = None) -> np.ndarray:
        probs = clip_probs(probs)
        calibrated = np.zeros_like(probs, dtype=float)
        for idx, model in enumerate(self.models):
            x = probs[:, idx]
            if model is None:
                calibrated[:, idx] = probs[:, idx]
            elif isinstance(model, float):
                calibrated[:, idx] = model
            else:
                calibrated[:, idx] = model.predict(x)
        return clip_probs(calibrated)


class EnsembleTemperatureScalingCalibrator(BaseCalibrator):
    def __init__(self, threshold: float = 0.5):
        super().__init__(name="ets", threshold=threshold)
        self.ts = TemperatureScalingCalibrator(threshold=threshold)
        self.weights = np.array([1.0, 0.0, 0.0], dtype=float)

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "EnsembleTemperatureScalingCalibrator":
        probs = clip_probs(cal_probs)
        labels = np.asarray(cal_labels, dtype=float)
        mask = np.asarray(cal_probs) >= self.threshold
        if not mask.any():
            self.weights = np.array([1.0, 0.0, 0.0])
            return self
        self.ts.fit(cal_probs, cal_labels, cal_logits)
        ts_probs = self.ts.predict(cal_probs, cal_logits)
        uniform = np.full_like(probs, 0.5, dtype=float)

        def objective(raw_weights: np.ndarray) -> float:
            weights = np.exp(raw_weights)
            weights = weights / weights.sum()
            mixed = weights[0] * probs + weights[1] * ts_probs + weights[2] * uniform
            return binary_cross_entropy(labels[mask], mixed[mask])

        result = minimize(objective, x0=np.zeros(3, dtype=float), method="L-BFGS-B")
        weights = np.exp(result.x)
        self.weights = weights / weights.sum()
        return self

    def predict(self, probs: np.ndarray, logits: Optional[np.ndarray] = None) -> np.ndarray:
        probs = clip_probs(probs)
        ts_probs = self.ts.predict(probs, logits)
        mixed = self.weights[0] * probs + self.weights[1] * ts_probs + self.weights[2] * 0.5
        return clip_probs(mixed)


class BinningCalibrator(BaseCalibrator):
    def __init__(self, name: str, threshold: float = 0.5, bins: int = 20):
        super().__init__(name=name, threshold=threshold)
        self.bins = bins
        self.edges: Optional[np.ndarray] = None
        self.values: Optional[np.ndarray] = None
        self.default_value = threshold

    def _recommended_mask(self, probs: np.ndarray) -> np.ndarray:
        return np.asarray(probs, dtype=float) >= self.threshold

    def _fit_from_edges(
        self, cal_probs: np.ndarray, cal_labels: np.ndarray, edges: np.ndarray
    ) -> None:
        probs = np.asarray(cal_probs, dtype=float)
        labels = np.asarray(cal_labels, dtype=float)
        mask = self._recommended_mask(probs)
        scores = probs[mask]
        targets = labels[mask]
        edges = np.asarray(edges, dtype=float)
        values = np.zeros(len(edges) - 1, dtype=float)
        default_value = float(targets.mean()) if targets.size else self.threshold
        for idx in range(len(values)):
            left = edges[idx]
            right = edges[idx + 1]
            if idx == len(values) - 1:
                in_bin = (scores >= left) & (scores <= right)
            else:
                in_bin = (scores >= left) & (scores < right)
            values[idx] = float(targets[in_bin].mean()) if in_bin.any() else default_value
        self.edges = edges
        self.values = values
        self.default_value = default_value

    def predict(self, probs: np.ndarray, logits: Optional[np.ndarray] = None) -> np.ndarray:
        calibrated = np.asarray(probs, dtype=float).copy()
        mask = self._recommended_mask(calibrated)
        scores = calibrated[mask]
        if scores.size == 0:
            return calibrated
        bin_indices = np.searchsorted(self.edges[1:], scores, side="right")
        bin_indices = np.clip(bin_indices, 0, len(self.values) - 1)
        calibrated[mask] = self.values[bin_indices]
        return clip_probs(calibrated)


class FixedWidthBinningCalibrator(BinningCalibrator):
    def __init__(self, threshold: float = 0.5, bins: int = 20):
        super().__init__(name="fw", threshold=threshold, bins=bins)

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "FixedWidthBinningCalibrator":
        edges = np.linspace(self.threshold, 1.0, self.bins + 1)
        self._fit_from_edges(cal_probs, cal_labels, edges)
        return self


class UniformMassBinningCalibrator(BinningCalibrator):
    def __init__(self, threshold: float = 0.5, bins: int = 20):
        super().__init__(name="um", threshold=threshold, bins=bins)

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "UniformMassBinningCalibrator":
        probs = np.asarray(cal_probs, dtype=float)
        mask = self._recommended_mask(probs)
        scores = probs[mask]
        if scores.size == 0:
            edges = np.linspace(self.threshold, 1.0, self.bins + 1)
        else:
            quantiles = np.linspace(0.0, 1.0, self.bins + 1)
            edges = np.quantile(scores, quantiles)
            edges[0] = self.threshold
            edges[-1] = 1.0
            edges = np.maximum.accumulate(edges)
        self._fit_from_edges(cal_probs, cal_labels, edges)
        return self


def false_negative_rate(mask: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    positives = labels.sum()
    if positives == 0:
        return 0.0
    true_positives = np.logical_and(mask, labels.astype(bool)).sum()
    return float(1.0 - true_positives / positives)


class ARCCalibrator(BinningCalibrator):
    def __init__(self, threshold: float = 0.5, bins: int = 20):
        super().__init__(name="arc", threshold=threshold, bins=bins)
        self.paper_alphas: Optional[np.ndarray] = None
        self.target_alphas: Optional[np.ndarray] = None
        self.cumulative_thresholds: Optional[np.ndarray] = None

    def _paper_alpha_schedule(self, alpha: float) -> np.ndarray:
        # Paper default: alpha_i = (B - i + 1) * alpha / B, i = 1..B.
        return np.array(
            [(self.bins - idx) * alpha / self.bins for idx in range(self.bins)], dtype=float
        )

    def _crc_adjust(self, alphas: np.ndarray, n_samples: int) -> np.ndarray:
        if n_samples <= 0:
            return alphas
        adjusted = ((n_samples + 1) / n_samples) * alphas - 1.0 / (n_samples + 1)
        adjusted = np.clip(adjusted, 0.0, 1.0)
        return adjusted

    def _fnr_for_threshold(self, scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
        mask = scores >= threshold
        return false_negative_rate(mask, labels)

    def _solve_threshold(
        self, scores: np.ndarray, labels: np.ndarray, target_alpha: float
    ) -> float:
        # Strictly-below cumulative positives reproduce scores >= candidate,
        # including ties, without a quadratic scan over every candidate.
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=int)
        order = np.argsort(scores, kind="stable")
        candidates, first = np.unique(scores[order], return_index=True)
        positives = labels.sum()
        below = np.concatenate(([0], np.cumsum(labels[order])))[first]
        fnrs = 1.0 - (positives - below) / positives if positives else np.zeros(len(candidates))
        feasible = np.where(fnrs <= target_alpha + 1e-12)[0]
        if feasible.size > 0:
            return float(candidates[feasible[-1]])
        nearest = int(np.argmin(np.abs(fnrs - target_alpha)))
        return float(candidates[nearest])

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
    ) -> "ARCCalibrator":
        probs = np.asarray(cal_probs, dtype=float)
        labels = np.asarray(cal_labels, dtype=int)
        full_recommended = probs >= self.threshold
        alpha = false_negative_rate(full_recommended, labels)

        scores = probs[full_recommended]
        targets = labels[full_recommended]
        if scores.size == 0:
            edges = np.linspace(self.threshold, 1.0, self.bins + 1)
            self._fit_from_edges(cal_probs, cal_labels, edges)
            self.paper_alphas = np.zeros(self.bins, dtype=float)
            self.target_alphas = np.zeros(self.bins, dtype=float)
            self.cumulative_thresholds = edges[::-1]
            return self

        paper_alphas = self._paper_alpha_schedule(alpha)
        target_alphas = self._crc_adjust(paper_alphas, scores.size)
        target_alphas = np.maximum.accumulate(target_alphas[::-1])[::-1]

        thresholds = [
            self._solve_threshold(scores, targets, target_alpha) for target_alpha in target_alphas
        ]
        thresholds = sorted(set(thresholds), reverse=True)

        edges = np.array(sorted(set([self.threshold, 1.0] + thresholds)), dtype=float)
        if edges[0] > self.threshold:
            edges = np.insert(edges, 0, self.threshold)
        if edges[-1] < 1.0:
            edges = np.append(edges, 1.0)

        self._fit_from_edges(cal_probs, cal_labels, edges)
        self.paper_alphas = paper_alphas
        self.target_alphas = target_alphas
        self.cumulative_thresholds = np.array(thresholds, dtype=float)
        return self


class CaGCNCalibrator(BaseCalibrator):
    """CaGCN adapted to binary medication nodes and patient graph batches.

    Each scalar recommendation logit is represented as two symmetric class
    logits. A two-layer GCN learns a positive temperature for every graph node,
    and calibration applies only ``z / temperature`` so the 0.5 decision is
    preserved. Sparse patient graphs may be embedded in a global drug vocabulary;
    ``node_mask`` excludes non-candidate padding nodes from fitting and prediction.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        hidden_dim: int = 16,
        epochs: int = 200,
        learning_rate: float = 1e-2,
        weight_decay: float = 5e-3,
        calibration_weight: float = 0.5,
        batch_size: int = 64,
        min_temperature: float = 1e-3,
        patience: int = 30,
        tolerance: float = 1e-7,
        max_grad_norm: float = 5.0,
        random_state: int = 42,
    ):
        super().__init__(name="cagcn", threshold=threshold)
        if not np.isclose(threshold, 0.5):
            raise ValueError(
                "CaGCN preserves the binary argmax decision and therefore requires threshold=0.5."
            )
        if hidden_dim <= 0 or epochs <= 0 or batch_size <= 0:
            raise ValueError("hidden_dim, epochs, and batch_size must be positive.")
        if learning_rate <= 0 or min_temperature <= 0:
            raise ValueError("learning_rate and min_temperature must be positive.")
        if calibration_weight < 0 or weight_decay < 0:
            raise ValueError("calibration_weight and weight_decay must be non-negative.")

        self.requires_adjacency = True
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.calibration_weight = float(calibration_weight)
        self.batch_size = int(batch_size)
        self.min_temperature = float(min_temperature)
        self.patience = int(patience)
        self.tolerance = float(tolerance)
        self.max_grad_norm = float(max_grad_norm)
        self.random_state = int(random_state)

        self.weight1: Optional[np.ndarray] = None
        self.bias1: Optional[np.ndarray] = None
        self.weight2: Optional[np.ndarray] = None
        self.bias2: Optional[np.ndarray] = None
        self.loss_history: List[float] = []
        self.epochs_run = 0
        self.last_temperatures: Optional[np.ndarray] = None

    @staticmethod
    def _softplus(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        return np.maximum(values, 0.0) + np.log1p(np.exp(-np.abs(values)))

    @staticmethod
    def _validate_adjacency(adjacency, n_samples: int, n_labels: int):
        if sparse.issparse(adjacency):
            graph = adjacency.astype(float).tocsr()
            if graph.shape != (n_labels, n_labels):
                raise ValueError(
                    f"Shared adjacency must have shape {(n_labels, n_labels)}, got {graph.shape}."
                )
            if not np.isfinite(graph.data).all() or (graph.data < 0).any():
                raise ValueError("Adjacency must contain finite non-negative values.")
            return graph

        if isinstance(adjacency, Sequence) and not isinstance(adjacency, np.ndarray):
            if len(adjacency) != n_samples:
                raise ValueError(
                    f"Sparse graph batch must contain {n_samples} patient graphs; got {len(adjacency)}."
                )
            graphs = []
            for index, item in enumerate(adjacency):
                graph = (
                    item.astype(float).tocsr()
                    if sparse.issparse(item)
                    else sparse.csr_matrix(item, dtype=float)
                )
                if graph.shape != (n_labels, n_labels):
                    raise ValueError(
                        f"Patient graph {index} must have shape {(n_labels, n_labels)}, "
                        f"got {graph.shape}."
                    )
                if not np.isfinite(graph.data).all() or (graph.data < 0).any():
                    raise ValueError(
                        f"Patient graph {index} must contain finite non-negative values."
                    )
                graphs.append(graph)
            return tuple(graphs)

        graph = np.asarray(adjacency, dtype=float)
        expected_shared = (n_labels, n_labels)
        expected_batched = (n_samples, n_labels, n_labels)
        if graph.ndim == 2 and graph.shape != expected_shared:
            raise ValueError(
                f"Shared adjacency must have shape {expected_shared}, got {graph.shape}."
            )
        if graph.ndim == 3 and graph.shape != expected_batched:
            raise ValueError(
                f"Batched adjacency must have shape {expected_batched}, got {graph.shape}."
            )
        if graph.ndim not in (2, 3):
            raise ValueError("Adjacency must have shape [K, K] or [N, K, K].")
        if not np.isfinite(graph).all() or (graph < 0).any():
            raise ValueError("Adjacency must contain finite non-negative values.")
        return graph

    @staticmethod
    def _validate_node_mask(node_mask: Optional[np.ndarray], shape) -> np.ndarray:
        if node_mask is None:
            return np.ones(shape, dtype=bool)
        mask = np.asarray(node_mask, dtype=bool)
        if mask.shape != shape:
            raise ValueError(f"node_mask must have shape {shape}, got {mask.shape}.")
        if not mask.any():
            raise ValueError("node_mask must contain at least one candidate node.")
        return mask

    @staticmethod
    def _normalize_sparse_adjacency(adjacency: sparse.spmatrix) -> sparse.csr_matrix:
        graph = adjacency.maximum(adjacency.T).tocsr()
        graph = graph + sparse.eye(graph.shape[0], dtype=float, format="csr")
        degree = np.asarray(graph.sum(axis=1)).reshape(-1)
        inv_sqrt = np.zeros_like(degree)
        positive = degree > 0
        inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
        scale = sparse.diags(inv_sqrt, format="csr")
        return (scale @ graph @ scale).tocsr()

    @staticmethod
    def _normalize_adjacency(adjacency):
        if sparse.issparse(adjacency):
            return CaGCNCalibrator._normalize_sparse_adjacency(adjacency)
        if isinstance(adjacency, Sequence) and not isinstance(adjacency, np.ndarray):
            return tuple(CaGCNCalibrator._normalize_sparse_adjacency(graph) for graph in adjacency)
        if adjacency.ndim == 2:
            graph = np.maximum(adjacency, adjacency.T).copy()
            graph += np.eye(graph.shape[0], dtype=float)
            degree = graph.sum(axis=1)
            inv_sqrt = np.zeros_like(degree)
            positive = degree > 0
            inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
            normalized = inv_sqrt[:, None] * graph * inv_sqrt[None, :]
            density = np.count_nonzero(normalized) / float(normalized.size)
            return sparse.csr_matrix(normalized) if density < 0.4 else normalized

        graph = np.maximum(adjacency, np.swapaxes(adjacency, -1, -2)).copy()
        graph += np.eye(graph.shape[-1], dtype=float)[None, :, :]
        degree = graph.sum(axis=-1)
        inv_sqrt = np.zeros_like(degree)
        positive = degree > 0
        inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
        return inv_sqrt[:, :, None] * graph * inv_sqrt[:, None, :]

    @staticmethod
    def _graph_matmul(adjacency, values: np.ndarray, transpose: bool = False) -> np.ndarray:
        if (
            isinstance(adjacency, Sequence)
            and not sparse.issparse(adjacency)
            and not isinstance(adjacency, np.ndarray)
        ):
            if len(adjacency) != values.shape[0]:
                raise ValueError("Sparse graph batch and value batch must have the same length.")
            propagated = []
            for graph, patient_values in zip(adjacency, values):
                operator = graph.T if transpose else graph
                propagated.append(np.asarray(operator @ patient_values))
            return np.stack(propagated, axis=0)
        if sparse.issparse(adjacency):
            graph = adjacency.T if transpose else adjacency
            batch, nodes, features = values.shape
            flattened = values.transpose(1, 0, 2).reshape(nodes, batch * features)
            propagated = graph @ flattened
            return np.asarray(propagated).reshape(nodes, batch, features).transpose(1, 0, 2)

        graph = np.asarray(adjacency, dtype=float)
        if transpose:
            graph = np.swapaxes(graph, -1, -2)
        if graph.ndim == 2:
            return np.einsum("ij,bjf->bif", graph, values, optimize=True)
        return np.matmul(graph, values)

    @staticmethod
    def _is_shared_adjacency(adjacency) -> bool:
        return sparse.issparse(adjacency) or (
            isinstance(adjacency, np.ndarray) and adjacency.ndim == 2
        )

    @staticmethod
    def _slice_adjacency(adjacency, indices):
        if CaGCNCalibrator._is_shared_adjacency(adjacency):
            return adjacency
        if isinstance(adjacency, np.ndarray):
            return adjacency[indices]
        return tuple(adjacency[int(index)] for index in np.asarray(indices).reshape(-1))

    def _initialize_parameters(self) -> None:
        rng = np.random.default_rng(self.random_state)
        limit = np.sqrt(6.0 / (2.0 + self.hidden_dim))
        self.weight1 = rng.uniform(-limit, limit, size=(2, self.hidden_dim))
        self.bias1 = np.zeros(self.hidden_dim, dtype=float)
        self.weight2 = rng.normal(scale=1e-2, size=self.hidden_dim)
        target = max(1.0 - self.min_temperature, 1e-6)
        self.bias2 = np.array([np.log(np.expm1(target))], dtype=float)

    def _parameters(self) -> Dict[str, np.ndarray]:
        return {
            "weight1": self.weight1,
            "bias1": self.bias1,
            "weight2": self.weight2,
            "bias2": self.bias2,
        }

    def _forward(self, logits: np.ndarray, adjacency, return_cache: bool = False):
        if self.weight1 is None:
            raise RuntimeError("CaGCN must be fitted before prediction.")
        binary_logits = np.stack([-0.5 * logits, 0.5 * logits], axis=-1)
        propagated_input = self._graph_matmul(adjacency, binary_logits)
        hidden_pre = propagated_input @ self.weight1 + self.bias1
        hidden = np.maximum(hidden_pre, 0.0)
        propagated_hidden = self._graph_matmul(adjacency, hidden)
        raw_temperature = propagated_hidden @ self.weight2 + self.bias2[0]
        temperature = self._softplus(raw_temperature) + self.min_temperature
        calibrated_logits = logits / temperature
        if not return_cache:
            return calibrated_logits, temperature
        cache = {
            "propagated_input": propagated_input,
            "hidden_pre": hidden_pre,
            "propagated_hidden": propagated_hidden,
            "raw_temperature": raw_temperature,
            "temperature": temperature,
            "calibrated_logits": calibrated_logits,
        }
        return calibrated_logits, temperature, cache

    def _loss_and_gradients(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        adjacency,
        node_mask: Optional[np.ndarray] = None,
    ):
        calibrated_logits, _, cache = self._forward(logits, adjacency, return_cache=True)
        probs = sigmoid(calibrated_logits)
        mask = self._validate_node_mask(node_mask, labels.shape).astype(float)
        count = float(mask.sum())

        clipped = clip_probs(probs)
        nll_terms = -(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))
        nll = float((nll_terms * mask).sum() / count)
        predictions = logits >= 0.0
        correct = predictions == labels.astype(bool)
        confidence = np.maximum(probs, 1.0 - probs)
        calibration_terms = np.where(correct, 2.0 * (1.0 - confidence), 2.0 * confidence - 1.0)
        calibration_loss = float((calibration_terms * mask).sum() / count)
        regularization = (
            0.5
            * self.weight_decay
            * (float(np.sum(self.weight1**2)) + float(np.sum(self.weight2**2)))
        )
        loss = nll + self.calibration_weight * calibration_loss + regularization

        grad_calibrated = (probs - labels) * mask / count
        confidence_direction = np.where(calibrated_logits >= 0.0, 1.0, -1.0)
        calibration_direction = np.where(correct, -2.0, 2.0)
        grad_confidence = confidence_direction * probs * (1.0 - probs)
        grad_calibrated += (
            self.calibration_weight * calibration_direction * grad_confidence * mask / count
        )

        temperature = cache["temperature"]
        grad_temperature = grad_calibrated * (-logits / (temperature**2))
        grad_raw_temperature = grad_temperature * sigmoid(cache["raw_temperature"])

        grad_weight2 = np.einsum(
            "bkh,bk->h", cache["propagated_hidden"], grad_raw_temperature, optimize=True
        )
        grad_weight2 += self.weight_decay * self.weight2
        grad_bias2 = np.array([grad_raw_temperature.sum()], dtype=float)

        grad_propagated_hidden = grad_raw_temperature[:, :, None] * self.weight2[None, None, :]
        grad_hidden = self._graph_matmul(adjacency, grad_propagated_hidden, transpose=True)
        grad_hidden_pre = grad_hidden * (cache["hidden_pre"] > 0.0)
        grad_weight1 = np.einsum(
            "bki,bkh->ih", cache["propagated_input"], grad_hidden_pre, optimize=True
        )
        grad_weight1 += self.weight_decay * self.weight1
        grad_bias1 = grad_hidden_pre.sum(axis=(0, 1))

        gradients = {
            "weight1": grad_weight1,
            "bias1": grad_bias1,
            "weight2": grad_weight2,
            "bias2": grad_bias2,
        }
        return float(loss), gradients

    def _clip_gradients(self, gradients: Dict[str, np.ndarray]) -> None:
        if self.max_grad_norm <= 0:
            return
        norm = np.sqrt(sum(float(np.sum(gradient**2)) for gradient in gradients.values()))
        if norm > self.max_grad_norm:
            scale = self.max_grad_norm / max(norm, EPS)
            for gradient in gradients.values():
                gradient *= scale

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        cal_logits: Optional[np.ndarray] = None,
        adjacency=None,
        node_mask: Optional[np.ndarray] = None,
        val_probs: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
        val_logits: Optional[np.ndarray] = None,
        val_adjacency=None,
        val_node_mask: Optional[np.ndarray] = None,
    ) -> "CaGCNCalibrator":
        probs = np.asarray(cal_probs, dtype=float)
        labels = np.asarray(cal_labels, dtype=float)
        if probs.ndim != 2 or labels.shape != probs.shape:
            raise ValueError(
                "cal_probs and cal_labels must have the same two-dimensional shape [N, K]."
            )
        if probs.shape[0] == 0 or probs.shape[1] == 0:
            raise ValueError("CaGCN requires at least one calibration sample and one drug label.")
        if not np.isin(labels, (0.0, 1.0)).all():
            raise ValueError("cal_labels must contain only binary 0/1 values.")
        if adjacency is None:
            raise ValueError("CaGCN requires adjacency with shape [K, K] or [N_cal, K, K].")
        logits = ensure_logits(probs, cal_logits)
        if logits.shape != probs.shape:
            raise ValueError("cal_logits must have the same shape as cal_probs.")
        mask = self._validate_node_mask(node_mask, probs.shape) & (probs >= self.threshold)
        if not mask.any():
            raise ValueError("CaGCN calibration set has no raw recommended nodes")

        graph = self._validate_adjacency(adjacency, probs.shape[0], probs.shape[1])
        normalized_graph = self._normalize_adjacency(graph)
        self._initialize_parameters()
        validation = None
        if (val_probs is None) != (val_labels is None):
            raise ValueError("Validation probabilities and labels must be supplied together")
        if val_probs is not None:
            vp = np.asarray(val_probs, dtype=float)
            vl = np.asarray(val_labels, dtype=float)
            if (
                vp.ndim != 2
                or vl.shape != vp.shape
                or vp.shape[1] != probs.shape[1]
                or vp.shape[0] == 0
            ):
                raise ValueError(
                    "Validation arrays must be nonempty [N_val, K] with the same drug columns"
                )
            if (
                not np.isfinite(vp).all()
                or np.any((vp < 0) | (vp > 1))
                or not np.isin(vl, (0, 1)).all()
            ):
                raise ValueError(
                    "Validation probabilities must lie in [0, 1] and labels must be binary"
                )
            vlogits = ensure_logits(vp, val_logits)
            if vlogits.shape != vp.shape or not np.isfinite(vlogits).all():
                raise ValueError(
                    "Validation logits must be finite and match validation probabilities"
                )
            vm = self._validate_node_mask(val_node_mask, vp.shape) & (vp >= self.threshold)
            if not vm.any():
                raise ValueError("Validation set has no raw recommended nodes")
            vg = val_adjacency
            if vg is None and (
                sparse.issparse(adjacency)
                or (isinstance(adjacency, np.ndarray) and adjacency.ndim == 2)
            ):
                vg = adjacency
            if vg is None:
                raise ValueError("Patient-specific validation graphs must be supplied separately")
            vg = self._normalize_adjacency(self._validate_adjacency(vg, vp.shape[0], vp.shape[1]))
            validation = (vlogits, vl, vg, vm)
        self.validation_loss_history = []
        self.selection_source = "validation" if validation is not None else "training"
        self.best_epoch = None

        parameters = self._parameters()
        first_moment = {name: np.zeros_like(value) for name, value in parameters.items()}
        second_moment = {name: np.zeros_like(value) for name, value in parameters.items()}
        rng = np.random.default_rng(self.random_state)
        step = 0
        best_loss = np.inf
        best_parameters = {name: value.copy() for name, value in parameters.items()}
        stale_epochs = 0
        self.loss_history = []

        for epoch in range(self.epochs):
            order = rng.permutation(probs.shape[0])
            epoch_loss = 0.0
            epoch_items = 0
            for start in range(0, probs.shape[0], self.batch_size):
                indices = order[start : start + self.batch_size]
                if not mask[indices].any():
                    continue
                batch_graph = self._slice_adjacency(normalized_graph, indices)
                loss, gradients = self._loss_and_gradients(
                    logits[indices], labels[indices], batch_graph, mask[indices]
                )
                self._clip_gradients(gradients)
                step += 1
                for name, parameter in parameters.items():
                    gradient = gradients[name]
                    first_moment[name] = 0.9 * first_moment[name] + 0.1 * gradient
                    second_moment[name] = 0.999 * second_moment[name] + 0.001 * (gradient**2)
                    moment_hat = first_moment[name] / (1.0 - 0.9**step)
                    variance_hat = second_moment[name] / (1.0 - 0.999**step)
                    parameter -= self.learning_rate * moment_hat / (np.sqrt(variance_hat) + EPS)
                epoch_loss += loss * int(mask[indices].sum())
                epoch_items += int(mask[indices].sum())

            mean_loss = epoch_loss / max(epoch_items, 1)
            self.loss_history.append(float(mean_loss))
            self.epochs_run = epoch + 1
            selection_loss = mean_loss
            if validation is not None:
                vlogits, vl, vg, vm = validation
                total_loss = 0.0
                total_items = 0
                for start in range(0, vl.shape[0], self.batch_size):
                    indices = np.arange(start, min(start + self.batch_size, vl.shape[0]))
                    count = int(vm[indices].sum())
                    if count == 0:
                        continue
                    loss, _ = self._loss_and_gradients(
                        vlogits[indices],
                        vl[indices],
                        self._slice_adjacency(vg, indices),
                        vm[indices],
                    )
                    total_loss += loss * count
                    total_items += count
                selection_loss = total_loss / total_items
                self.validation_loss_history.append(float(selection_loss))
            if selection_loss < best_loss - self.tolerance:
                best_loss = selection_loss
                self.best_epoch = epoch + 1
                best_parameters = {name: value.copy() for name, value in parameters.items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if self.patience > 0 and stale_epochs >= self.patience:
                    break

        for name, value in best_parameters.items():
            getattr(self, name)[...] = value
        return self

    def predict(
        self,
        probs: np.ndarray,
        logits: Optional[np.ndarray] = None,
        adjacency=None,
        node_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        probs = np.asarray(probs, dtype=float)
        if probs.ndim != 2:
            raise ValueError("probs must have shape [N, K].")
        if adjacency is None:
            raise ValueError("CaGCN requires adjacency with shape [K, K] or [N, K, K].")
        logits = ensure_logits(probs, logits)
        mask = self._validate_node_mask(node_mask, probs.shape)
        graph = self._validate_adjacency(adjacency, probs.shape[0], probs.shape[1])
        normalized_graph = self._normalize_adjacency(graph)

        calibrated = probs.copy()
        temperatures = np.ones_like(probs, dtype=float)
        for start in range(0, probs.shape[0], self.batch_size):
            end = min(start + self.batch_size, probs.shape[0])
            indices = np.arange(start, end)
            batch_graph = self._slice_adjacency(normalized_graph, indices)
            calibrated_logits, batch_temperatures = self._forward(logits[start:end], batch_graph)
            batch_mask = mask[start:end]
            calibrated[start:end] = np.where(
                batch_mask, sigmoid(calibrated_logits), calibrated[start:end]
            )
            temperatures[start:end] = np.where(
                batch_mask, batch_temperatures, temperatures[start:end]
            )
        self.last_temperatures = temperatures
        calibrated = clip_probs(calibrated)
        calibrated[~mask] = probs[~mask]
        return calibrated


def build_calibrator(method, seed=13):
    factories = {
        "uncal": UncalibratedCalibrator,
        "ts": TemperatureScalingCalibrator,
        "vs": VectorScalingCalibrator,
        "ets": EnsembleTemperatureScalingCalibrator,
        "ps": PlattScalingCalibrator,
        "ir": IsotonicRegressionCalibrator,
        "fw": FixedWidthBinningCalibrator,
        "um": UniformMassBinningCalibrator,
        "arc": ARCCalibrator,
        "cagcn": CaGCNCalibrator,
    }
    if method not in factories:
        raise ValueError(f"Unknown calibration method: {method}")
    return factories[method](**({"random_state": seed} if method == "cagcn" else {}))
