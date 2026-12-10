"""Runtime code must stay guide-agnostic: domain words live only in config/domain_packs/*.yaml."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCANNED_DIRS = ("services", "providers", "telephony", "retrieval", "orchestration", "tools", "api", "platform_core")
EXCLUDED = {
    ROOT / "providers" / "chat" / "mock.py",
}
BANNED = (
    "subhadra",
    "suvadra",
    "odisha",
    "orissa",
    "jana seva",
    "jana_seva",
    "janaseva",
    "domicile",
    "kendrapara",
    "kalabuda",
    "edistrict",
    "bhubaneswar",
)
_BANNED_RE = re.compile("|".join(re.escape(t) for t in BANNED), re.IGNORECASE)


def _python_files():
    for d in SCANNED_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            if path in EXCLUDED or "__pycache__" in path.parts:
                continue
            yield path


def test_no_domain_terms_in_runtime_code():
    offenders = []
    for path in _python_files():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            m = _BANNED_RE.search(line)
            if m:
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: '{m.group(0)}'")
    assert not offenders, "Domain terms belong in config/domain_packs/*.yaml:\n" + "\n".join(offenders[:40])


def test_domain_terms_are_available_from_packs():
    packs_dir = ROOT / "config" / "domain_packs"
    text = "\n".join(p.read_text(encoding="utf-8").lower() for p in packs_dir.glob("*.yaml"))
    for term in ("subhadra", "domicile", "edistrict"):
        assert term in text
