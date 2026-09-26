from __future__ import annotations

import torch


class FairItemEvaluator:
    """Shared SID/item evaluator used unchanged by TIGER and DiffGRM."""

    def __init__(self, config: dict, tokenizer) -> None:
        self.config = config
        self.tokenizer = tokenizer
        configured_topk = [int(k) for k in config["topk"]]
        if not configured_topk or any(k <= 0 for k in configured_topk):
            raise ValueError("topk must contain positive integers")
        self.maxk = max(configured_topk)
        self.weighted_score_k = int(
            config.get("weighted_score_k", self.maxk)
        )
        if self.weighted_score_k not in configured_topk:
            raise ValueError("weighted_score_k must be included in topk")
        self.evaluation_level = str(config.get("evaluation_level", "sid")).lower()
        if self.evaluation_level not in {"sid", "item"}:
            raise ValueError("evaluation_level must be either 'sid' or 'item'")

    def _rank_items(self, sid_rows: torch.Tensor) -> list[int]:
        ranked = []
        seen = set()
        for row in sid_rows:
            codebooks = tuple(int(value) for value in row.tolist())
            for item_id in self.tokenizer.cb_tuple_to_item_ids(codebooks):
                item_id = int(item_id)
                if item_id > 0 and item_id not in seen:
                    seen.add(item_id)
                    ranked.append(item_id)
                    if len(ranked) == self.maxk:
                        return ranked
        return ranked

    def _item_hits(
        self,
        preds: torch.Tensor,
        target_item_ids: torch.Tensor,
    ) -> torch.Tensor:
        hits = torch.zeros(preds.size(0), self.maxk, dtype=torch.bool)
        for index in range(preds.size(0)):
            ranked = self._rank_items(preds[index])
            target = int(target_item_ids[index])
            if target in ranked:
                hits[index, ranked.index(target)] = True
        return hits

    def _sid_hits(self, preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        matches = preds.eq(labels.unsqueeze(1)).all(dim=-1)
        hits = torch.zeros(preds.size(0), self.maxk, dtype=torch.bool)
        width = min(matches.size(1), self.maxk)
        hits[:, :width] = matches[:, :width]
        first = hits.float().argmax(dim=1)
        has_hit = hits.any(dim=1)
        hits.zero_()
        hits[torch.arange(hits.size(0))[has_hit], first[has_hit]] = True
        return hits

    def calculate_metrics(
        self,
        preds: torch.Tensor,
        labels: torch.Tensor,
        target_item_ids: torch.Tensor | None = None,
        suffix: str = "",
    ) -> dict[str, torch.Tensor]:
        preds = preds.detach().cpu()
        labels = labels.detach().cpu()
        if self.evaluation_level == "item":
            if target_item_ids is None:
                raise ValueError("item-level evaluation requires target_item_ids")
            hits = self._item_hits(preds, target_item_ids.detach().cpu())
        else:
            hits = self._sid_hits(preds, labels)

        results = {}
        ranks = torch.arange(1, self.maxk + 1, dtype=torch.float32)
        discounts = 1.0 / torch.log2(ranks + 1.0)
        for k in self.config["topk"]:
            k = int(k)
            results[f"recall@{k}{suffix}"] = hits[:, :k].any(dim=1).float()
            results[f"ndcg@{k}{suffix}"] = (
                hits[:, :k].float() * discounts[:k]
            ).sum(dim=1)

        monitor_k = self.weighted_score_k
        results[f"weighted_score{suffix}"] = (
            0.8 * results[f"ndcg@{monitor_k}{suffix}"]
            + 0.2 * results[f"recall@{monitor_k}{suffix}"]
        )

        flattened = preds.reshape(-1, preds.size(-1))
        legal_count = sum(
            self.tokenizer.codebooks_to_item_id(row.tolist()) is not None
            for row in flattened
        )
        total = max(flattened.size(0), 1)
        unique_count = len({tuple(int(value) for value in row) for row in flattened})
        results[f"legal_ratio{suffix}"] = torch.tensor(
            [legal_count / total], dtype=torch.float32
        )
        results[f"duplicate_ratio{suffix}"] = torch.tensor(
            [1.0 - unique_count / total], dtype=torch.float32
        )

        duplicate_at_10 = []
        width = min(10, preds.size(1))
        for sample in preds:
            unique = len(
                {tuple(int(value) for value in row) for row in sample[:width]}
            )
            duplicate_at_10.append(1.0 - unique / max(width, 1))
        results[f"dup@10{suffix}"] = torch.tensor(
            duplicate_at_10, dtype=torch.float32
        )
        return results
