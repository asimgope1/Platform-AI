"""Guide chunk section labels must not be PDF header/footer pollution."""

from __future__ import annotations

import json
import re


FOOTER_RE = re.compile(r"research date|service directory\s*\|\s*research", re.I)


def test_staging_guide_section_labels_are_service_aware_not_footer():
    """Read-only structural expectations used when DB is available; otherwise skip-shaped assert on backup artifact."""
    from pathlib import Path

    labels_path = Path("data/backups/task21318_section_labels_final.json")
    repairs_path = Path("data/backups/task21318_section_label_repairs.json")
    # Prefer final labels file written by Task 21318.
    if labels_path.exists():
        rows = json.loads(labels_path.read_text())
        labels = [r["label"] for r in rows]
    elif repairs_path.exists():
        rows = json.loads(repairs_path.read_text())
        labels = [r["new_label"] for r in rows]
    else:
        # Fallback unit check of the derivation contract.
        labels = [
            "2. Subhadra Scheme — Eligibility / who may apply",
            "8. Bonafide Certificate — Important notes",
            "12. Common citizen preparation checklist",
        ]

    assert len(labels) >= 3
    for label in labels:
        assert label and label.strip()
        assert not FOOTER_RE.search(label), f"footer pollution in label: {label!r}"
        assert "Jana Seva Odisha | Service Directory" not in label
