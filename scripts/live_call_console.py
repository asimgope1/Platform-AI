"""Live call console: follows logs/server.log and prints call lifecycle lines.

Usage:
  python3 scripts/live_call_console.py            # follow (Ctrl+C to stop)
  python3 scripts/live_call_console.py --once     # print last 60 relevant lines and exit

Shows timestamped [IVR]/[PBX]/voice-learning lines plus a live header with
active-call count from logs/cdr.jsonl. Every line is also appended to
logs/live_console.log so the console can be inspected after the fact.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "server.log"
CDR = ROOT / "logs" / "cdr.jsonl"
OUT = ROOT / "logs" / "live_console.log"

# Lines worth watching on the console.
PATTERN = re.compile(
    r"(\[IVR\]|\[PBX\]|\[Voice Learning\]|\[IVR\] Guide|Guide answer|gemma_assisted|Gemma|GuideQuality|AI reply|transfer|Call (started|ended)|barge-in|DTMF|Stored conversation|response_source|Guide answer)"
)
TS_RE = re.compile(r'"timestamp": "([^"]+)"')
MSG_RE = re.compile(r'"message": "(.*)", "request_id"')


def interesting(line: str) -> bool:
    return bool(PATTERN.search(line))


def format_line(line: str) -> str:
    ts = TS_RE.search(line)
    msg = MSG_RE.search(line)
    if msg:
        raw = msg.group(1)
        try:
            # Proper JSON-string decode: turns \ud83d\udcde pairs into real emoji.
            text = json.loads(f'"{raw}"')
        except Exception:
            text = raw.encode("unicode_escape", errors="ignore").decode("utf-8", errors="ignore")
        stamp = ts.group(1)[11:19] if ts else ""
        return f"{stamp}  {text}"
    return line.strip()


def active_calls() -> int:
    try:
        lines = CDR.read_text().strip().splitlines()
        if not lines:
            return 0
        last = json.loads(lines[-1])
        return 1 if time.time() - float(last.get("end_ts") or 0) < 120 else 0
    except Exception:
        return 0


def recent_cdrs(n: int = 3) -> list[str]:
    out: list[str] = []
    try:
        for line in CDR.read_text().strip().splitlines()[-n:]:
            d = json.loads(line)
            out.append(
                f"  CDR {str(d.get('call_uuid'))[:8]}  {d.get('disposition')}  "
                f"{round(float(d.get('duration_sec') or 0), 1)}s  {d.get('queue')}"
            )
    except Exception:
        pass
    return out


def emit(text: str, out_fh) -> None:
    print(text, flush=True)
    out_fh.write(text + "\n")
    out_fh.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description="Live call console")
    ap.add_argument("--once", action="store_true", help="print last 60 relevant lines and exit")
    ap.add_argument("--backlog", type=int, default=60)
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_fh = open(OUT, "a", encoding="utf-8")

    emit("=" * 78, out_fh)
    emit(f"LIVE CALL CONSOLE  started={time.strftime('%H:%M:%S')}  log={LOG.name}", out_fh)
    emit("=" * 78, out_fh)

    with open(LOG, encoding="utf-8", errors="replace") as fh:
        backlog = [ln for ln in fh.readlines() if interesting(ln)]
        for ln in backlog[-args.backlog :]:
            emit(format_line(ln), out_fh)
        emit(f"-- live (active calls: {active_calls()}) --", out_fh)
        for cdr in recent_cdrs():
            emit(cdr, out_fh)
        if args.once:
            return 0
        fh.seek(0, 2)  # end of file
        last_header = 0.0
        while True:
            ln = fh.readline()
            if ln:
                if interesting(ln):
                    emit(format_line(ln), out_fh)
                continue
            if time.time() - last_header > 15:
                last_header = time.time()
                emit(f"-- heartbeat {time.strftime('%H:%M:%S')}  active={active_calls()} --", out_fh)
            time.sleep(0.3)


if __name__ == "__main__":
    sys.exit(main())
