"""Lightweight E5-based multilingual DomainDecisionClassifier.

Uses `query: ` / `passage: ` prefixes and cosine similarity against curated
prototype examples. Always fails closed on empty input or errors.
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from services.voice.orchestration.domain_decision import DomainClassification, DomainDecision
from services.voice.orchestration.domain_examples import DEFAULT_DOMAIN_EXAMPLES

logger = logging.getLogger(__name__)

EmbedFn = Callable[[Sequence[str]], List[List[float]]]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class DomainDecisionClassifier:
    """Deterministic prototype-similarity classifier over multilingual E5 embeddings."""

    def __init__(
        self,
        embed_fn: EmbedFn,
        examples: Optional[Dict[DomainDecision, List[str]]] = None,
        *,
        in_domain_threshold: float = 0.80,
        out_of_domain_threshold: float = 0.78,
        unsupported_threshold: float = 0.82,
        margin: float = 0.04,
    ) -> None:
        self._embed_fn = embed_fn
        self._examples = examples or DEFAULT_DOMAIN_EXAMPLES
        self.in_domain_threshold = in_domain_threshold
        self.out_of_domain_threshold = out_of_domain_threshold
        self.unsupported_threshold = unsupported_threshold
        self.margin = margin
        self._prototypes: Dict[DomainDecision, List[Tuple[str, List[float]]]] = {}

    def _ensure_prototypes(self) -> None:
        if self._prototypes:
            return
        texts: List[str] = []
        meta: List[Tuple[DomainDecision, str]] = []
        for label, items in self._examples.items():
            for item in items:
                texts.append(f"passage: {item}")
                meta.append((label, item))
        vectors = self._embed_fn(texts)
        grouped: Dict[DomainDecision, List[Tuple[str, List[float]]]] = {d: [] for d in DomainDecision}
        for (label, item), vec in zip(meta, vectors):
            grouped[label].append((item, vec))
        self._prototypes = grouped

    def _best_score(self, q_vec: Sequence[float], label: DomainDecision) -> Tuple[float, Optional[str]]:
        best_s = -1.0
        best_ex: Optional[str] = None
        for ex, vec in self._prototypes.get(label, []):
            s = _cosine(q_vec, vec)
            if s > best_s:
                best_s = s
                best_ex = ex
        return (best_s if best_s >= 0.0 else 0.0), best_ex

    def classify(self, transcript: str) -> DomainClassification:
        raw = (transcript or "").strip()
        if not raw:
            return DomainClassification(
                decision=DomainDecision.AMBIGUOUS,
                confidence=0.0,
                reason="empty_transcript",
            )
        try:
            self._ensure_prototypes()
            q_vec = self._embed_fn([f"query: {raw}"])[0]
            in_s, in_ex = self._best_score(q_vec, DomainDecision.IN_DOMAIN)
            out_s, out_ex = self._best_score(q_vec, DomainDecision.OUT_OF_DOMAIN)
            unsup_s, unsup_ex = self._best_score(q_vec, DomainDecision.IN_DOMAIN_UNSUPPORTED)
            amb_s, amb_ex = self._best_score(q_vec, DomainDecision.AMBIGUOUS)

            if unsup_s >= self.unsupported_threshold and unsup_s >= in_s - 0.01:
                return DomainClassification(
                    decision=DomainDecision.IN_DOMAIN_UNSUPPORTED,
                    confidence=round(unsup_s, 4),
                    in_domain_score=round(in_s, 4),
                    out_of_domain_score=round(out_s, 4),
                    unsupported_score=round(unsup_s, 4),
                    matched_example=unsup_ex,
                    reason="unsupported_in_domain",
                )
            if out_s >= self.out_of_domain_threshold and (out_s - in_s) >= self.margin:
                return DomainClassification(
                    decision=DomainDecision.OUT_OF_DOMAIN,
                    confidence=round(out_s, 4),
                    in_domain_score=round(in_s, 4),
                    out_of_domain_score=round(out_s, 4),
                    unsupported_score=round(unsup_s, 4),
                    matched_example=out_ex,
                    reason="out_of_domain_match",
                )
            if in_s >= self.in_domain_threshold and (in_s - out_s) >= self.margin and in_s >= amb_s - 0.01:
                return DomainClassification(
                    decision=DomainDecision.IN_DOMAIN,
                    confidence=round(in_s, 4),
                    in_domain_score=round(in_s, 4),
                    out_of_domain_score=round(out_s, 4),
                    unsupported_score=round(unsup_s, 4),
                    matched_example=in_ex,
                    reason="in_domain_match",
                )
            return DomainClassification(
                decision=DomainDecision.AMBIGUOUS,
                confidence=round(max(amb_s, in_s, out_s), 4),
                in_domain_score=round(in_s, 4),
                out_of_domain_score=round(out_s, 4),
                unsupported_score=round(unsup_s, 4),
                matched_example=amb_ex,
                reason="below_threshold_or_margin",
            )
        except Exception as exc:
            logger.warning("[DomainClassifier] failed closed: %s", exc)
            return DomainClassification(
                decision=DomainDecision.AMBIGUOUS,
                confidence=0.0,
                reason="classifier_error",
            )
