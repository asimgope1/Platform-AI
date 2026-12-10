"""Call Sentiment Analysis & Call-Quality Scoring (Section 1.2)."""

from __future__ import annotations

from dataclasses import dataclass

_POSITIVE_WORDS = {
    "thank", "thanks", "dhanyawad", "dhanyabad", "good", "great", "helpful",
    "resolved", "clear", "ok", "okay", "accha", "bhalo",
}
_NEGATIVE_WORDS = {
    "bad", "worst", "useless", "angry", "problem", "issue", "failed", "not working",
    "complaint", "delay", "stuck", "bakwas", "kharab", "wrong",
}


@dataclass
class CallQualityReport:
    sentiment_label: str  # positive | neutral | negative
    sentiment_score: float  # -1.0 to +1.0
    quality_score: float  # 0.0 to 1.0
    turn_count: int


def score_call_session(
    caller_utterances: list[str],
    *,
    resolved: bool = True,
    avg_latency_ms: float = 800.0,
) -> CallQualityReport:
    """Compute sentiment and overall call-quality score for a completed call."""
    pos_hits = 0
    neg_hits = 0
    for utt in caller_utterances:
        low = (utt or "").lower()
        pos_hits += sum(1 for w in _POSITIVE_WORDS if w in low)
        neg_hits += sum(1 for w in _NEGATIVE_WORDS if w in low)

    total = pos_hits + neg_hits
    if total == 0:
        sentiment_score = 0.0
        sentiment_label = "neutral"
    else:
        sentiment_score = round((pos_hits - neg_hits) / total, 2)
        if sentiment_score > 0.15:
            sentiment_label = "positive"
        elif sentiment_score < -0.15:
            sentiment_label = "negative"
        else:
            sentiment_label = "neutral"

    quality = 0.5
    if resolved:
        quality += 0.25
    if avg_latency_ms <= 1500:
        quality += 0.15
    if sentiment_label != "negative":
        quality += 0.10

    return CallQualityReport(
        sentiment_label=sentiment_label,
        sentiment_score=sentiment_score,
        quality_score=round(min(1.0, max(0.0, quality)), 2),
        turn_count=len(caller_utterances),
    )
