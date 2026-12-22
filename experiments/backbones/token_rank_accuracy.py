"""Tie-neutral accuracy diagnostics for token-frequency/confidence rankings."""

from __future__ import annotations

import torch


def detached_confidence(logits: torch.Tensor, metric: str = "msp") -> torch.Tensor:
    """Return detached per-position confidence, where lower means harder."""
    probabilities = torch.softmax(logits.detach().float(), dim=-1)
    metric = str(metric).lower()
    if metric == "msp":
        return probabilities.max(dim=-1).values
    if metric == "entropy":
        return (probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    raise ValueError("confidence metric must be 'msp' or 'entropy'")


def fractional_rank_weights(scores):
    """Position-to-rank weights [B,P,R], ascending, averaging exact ties.

    Four zero frequencies contribute 1/4 to every rank, rather than assigning
    the first physical position an artificial lowest-frequency rank.
    """
    if scores.ndim != 2 or not bool(torch.isfinite(scores).all()):
        raise ValueError("rank scores must be finite [batch, positions] values")
    lower = scores.unsqueeze(-1).gt(scores.unsqueeze(-2)).sum(dim=-1)
    equal = scores.unsqueeze(-1).eq(scores.unsqueeze(-2)).sum(dim=-1)
    ranks = torch.arange(scores.size(1), device=scores.device)
    membership = ranks.ge(lower.unsqueeze(-1)) & ranks.lt((lower + equal).unsqueeze(-1))
    return membership.double() / equal.unsqueeze(-1)


class TokenRankAccumulator:
    MSP_EDGES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)

    def __init__(self, n_positions, device, confidence_metric="msp"):
        self.n_positions, self.device = n_positions, device
        self.confidence_metric = confidence_metric
        self.current = {}
        self.matrices = {}
        self.composition = {}
        self.frequency_values = {}
        self.confidence_values = {}

    def set_scores(self, frequencies, confidence):
        self.current = {}
        for name, scores in [("history_frequency", frequencies), ("initial_confidence", confidence)]:
            weights = fractional_rank_weights(scores)
            ties = scores.unsqueeze(-1).eq(scores.unsqueeze(-2)).sum(dim=-1).gt(1)
            self.current[name] = (scores.double(), weights, ties)
            values = weights.sum(dim=0).transpose(0, 1)
            self.composition.setdefault(name, torch.zeros_like(values)).add_(values)
        self.frequency_indices = frequencies.long()
        self.frequency_bins = int(frequencies.max()) + 1
        if self.confidence_metric == "msp":
            boundaries = torch.tensor(self.MSP_EDGES[1:-1], device=confidence.device, dtype=confidence.dtype)
            self.confidence_indices = torch.bucketize(confidence.contiguous(), boundaries)

    def _histogram_update(self, store, setting, indices, values, n_bins):
        if setting not in store:
            store[setting] = torch.zeros(n_bins, values.size(-1), dtype=torch.float64, device=self.device)
        elif store[setting].size(0) < n_bins:
            extra = torch.zeros(n_bins - store[setting].size(0), values.size(-1), dtype=torch.float64, device=self.device)
            store[setting] = torch.cat([store[setting], extra])
        store[setting].scatter_add_(0, indices.reshape(-1, 1).expand(-1, values.size(-1)), values.reshape(-1, values.size(-1)))

    def update(self, setting, predicted, labels, active, nll=None):
        count = active.double()
        correct = (predicted.eq(labels) & active).double()
        nll_sum = nll.double() * count if nll is not None else count * 0
        nll_count = count if nll is not None else count * 0
        for name, (score, weights, ties) in self.current.items():
            values = torch.stack([count, correct, nll_sum, nll_count,
                                  score * count, ties.double() * count], dim=-1)
            # Keep physical position as well as difficulty rank for auditing
            # whether a rank curve merely reflects a fixed codebook position.
            matrix = torch.einsum("bpr,bpc->rpc", weights, values)
            self.matrices.setdefault((name, setting), torch.zeros_like(matrix)).add_(matrix)
            if name == "history_frequency":
                self._histogram_update(self.frequency_values, setting, self.frequency_indices, values, self.frequency_bins)
            elif self.confidence_metric == "msp":
                self._histogram_update(self.confidence_values, setting, self.confidence_indices, values, len(self.MSP_EDGES) - 1)

    @staticmethod
    def _values(vector):
        n, hit, loss, nll_n, score_sum, tied = vector
        return {"weighted_predictions": n, "weighted_correct": hit,
                "accuracy": hit / n if n else "", "mean_nll": loss / nll_n if nll_n else "",
                "mean_sort_score": score_sum / n if n else "", "tied_fraction": tied / n if n else ""}

    def rows(self):
        ranks, physical, composition, frequency, confidence = [], [], [], [], []
        for (score, setting), matrix in sorted(self.matrices.items()):
            totals = matrix.sum(dim=1).cpu().tolist()
            for rank, vector in enumerate(totals, 1):
                if vector[0]:
                    ranks.append({"score": score, "setting": setting, "rank_low_to_high": rank, **self._values(vector)})
            for rank, positions in enumerate(matrix.cpu().tolist(), 1):
                for position, vector in enumerate(positions, 1):
                    if vector[0]:
                        physical.append({"score": score, "setting": setting, "rank_low_to_high": rank,
                                         "physical_position": position, **self._values(vector)})
        for score, matrix in sorted(self.composition.items()):
            values = matrix.cpu().tolist()
            for rank, positions in enumerate(values, 1):
                n = sum(positions)
                for position, count in enumerate(positions, 1):
                    composition.append({"score": score, "rank_low_to_high": rank, "physical_position": position,
                                        "weighted_count": count, "position_share": count / n if n else ""})
        for setting, matrix in sorted(self.frequency_values.items()):
            for value, vector in enumerate(matrix.cpu().tolist()):
                if vector[0]:
                    frequency.append({"setting": setting, "history_frequency": value, **self._values(vector)})
        for setting, matrix in sorted(self.confidence_values.items()):
            for index, vector in enumerate(matrix.cpu().tolist()):
                if vector[0]:
                    confidence.append({"setting": setting, "confidence_metric": "msp",
                                       "bin_lower": self.MSP_EDGES[index], "bin_upper": self.MSP_EDGES[index + 1],
                                       **self._values(vector)})
        return {"rank_accuracy": ranks, "rank_by_physical_position": physical,
                "rank_position_composition": composition, "accuracy_by_frequency_value": frequency,
                "accuracy_by_confidence_bin": confidence}
