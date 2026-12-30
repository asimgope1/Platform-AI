"""Structured decision contract for closed-domain voice authorization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class DomainDecision(str, Enum):
    IN_DOMAIN = "in_domain"
    OUT_OF_DOMAIN = "out_of_domain"
    AMBIGUOUS = "ambiguous"
    IN_DOMAIN_UNSUPPORTED = "in_domain_unsupported"


@dataclass(frozen=True)
class DomainClassification:
    decision: DomainDecision
    confidence: float
    in_domain_score: float = 0.0
    out_of_domain_score: float = 0.0
    unsupported_score: float = 0.0
    matched_example: Optional[str] = None
    reason: str = ""
