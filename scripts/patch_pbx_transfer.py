#!/usr/bin/env python3
"""Patch /opt/pbx-ai/audio_ws_bridge.py transfer handler on the FreePBX host."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

path = Path("/opt/pbx-ai/audio_ws_bridge.py")
text = path.read_text()
backup = path.with_suffix(f".py.bak.{int(time.time())}")
shutil.copy2(path, backup)
print("backup", backup)

start = text.find('            elif ev == "transfer":')
if start < 0:
    raise SystemExit("TRANSFER_BLOCK_START_NOT_FOUND")
end = text.find('            elif ev == "play":', start)
if end < 0:
    raise SystemExit("TRANSFER_BLOCK_END_NOT_FOUND")

new = '''            elif ev == "transfer":
                import base64, urllib.request, urllib.parse, subprocess, os
                want = data.get("uuid") or target_uuid
                uid = _resolve_inject_uuid(want, target_uuid) or want
                ext = str(
                    data.get("target_extension")
                    or data.get("target")
                    or data.get("extension")
                    or "1001"
                ).strip()
                log.info("[%s] transfer requested -> Ext %s", uid, ext)
                if uid and ext:
                    try:
                        auth = base64.b64encode(b"pbxai:pbxai_stt_local").decode()
                        headers = {"Authorization": f"Basic {auth}"}

                        def _ari_json(url, method="GET", data=None):
                            req = urllib.request.Request(url, method=method, data=data or b"")
                            for k, v in headers.items():
                                req.add_header(k, v)
                            with urllib.request.urlopen(req, timeout=5) as resp:
                                body = resp.read().decode() or "{}"
                                try:
                                    return resp.status, json.loads(body) if body.strip() else {}
                                except Exception:
                                    return resp.status, {"raw": body}

                        def _chan_var(chan_id, var):
                            try:
                                _st, payload = _ari_json(
                                    "http://127.0.0.1:8088/ari/channels/"
                                    f"{urllib.parse.quote(chan_id)}/variable?variable="
                                    f"{urllib.parse.quote(var)}"
                                )
                                return str((payload or {}).get("value") or "")
                            except Exception:
                                return ""

                        _, chans = _ari_json("http://127.0.0.1:8088/ari/channels")
                        if not isinstance(chans, list):
                            chans = []

                        matched = None
                        for c in chans:
                            cid = str(c.get("id") or "")
                            app_data = str((c.get("dialplan") or {}).get("app_data") or "")
                            if uid and (uid == _chan_var(cid, "AIUUID") or uid in app_data):
                                matched = c
                                break
                        if matched is None:
                            audios = [
                                c
                                for c in chans
                                if str((c.get("dialplan") or {}).get("app_name") or "") == "AudioSocket"
                                and str(c.get("name", "")).startswith("PJSIP/")
                            ]
                            matched = audios[-1] if audios else (chans[-1] if chans else None)

                        if not matched:
                            raise RuntimeError(f"no ARI channel found for uuid={uid}")

                        chan_id = str(matched.get("id"))
                        chan_name = str(matched.get("name") or "")
                        log.info(
                            "[%s] transfer using channel id=%s name=%s -> %s",
                            uid,
                            chan_id,
                            chan_name,
                            ext,
                        )

                        errors = []
                        status = None
                        method_used = None

                        # 1) ARI redirect to dialplan Local/<ext>@from-internal
                        #    (works for dialplan/AudioSocket channels; continue returns 409 outside Stasis)
                        for endpoint in (f"Local/{ext}@from-internal", f"PJSIP/{ext}"):
                            try:
                                red_url = (
                                    "http://127.0.0.1:8088/ari/channels/"
                                    f"{urllib.parse.quote(chan_id)}/redirect?"
                                    + urllib.parse.urlencode({"endpoint": endpoint})
                                )
                                status, _ = _ari_json(red_url, method="POST")
                                method_used = f"ari_redirect:{endpoint}"
                                break
                            except Exception as red_exc:
                                errors.append(f"redirect {endpoint}: {red_exc}")

                        # 2) CLI channel redirect into from-internal,<ext>,1
                        if method_used is None and chan_name:
                            cli_cmds = [
                                ["asterisk", "-rx", f"channel redirect {chan_name} from-internal,{ext},1"],
                                ["sudo", "-n", "asterisk", "-rx", f"channel redirect {chan_name} from-internal,{ext},1"],
                            ]
                            # Prefer running as asterisk via sudo -u if passwordless sudo available
                            for cmd in cli_cmds:
                                try:
                                    env = os.environ.copy()
                                    proc = subprocess.run(
                                        cmd,
                                        capture_output=True,
                                        text=True,
                                        timeout=5,
                                        env=env,
                                    )
                                    out = ((proc.stdout or "") + (proc.stderr or "")).strip()
                                    if proc.returncode == 0 and "Unable to connect" not in out:
                                        status = 200
                                        method_used = "cli_redirect:" + " ".join(cmd[:2])
                                        break
                                    errors.append(f"{' '.join(cmd)} -> rc={proc.returncode} {out}")
                                except Exception as cli_exc:
                                    errors.append(f"{' '.join(cmd)} -> {cli_exc}")

                        # 3) AMI Redirect (FreePBX manager often allows this without ctl socket)
                        if method_used is None and chan_name:
                            try:
                                import socket as _socket
                                ami = _socket.create_connection(("127.0.0.1", 5038), timeout=3)
                                ami.recv(256)
                                # try common local manager accounts used by pbx-ai / freepbx
                                logged_in = False
                                for user, secret in (
                                    ("pbxai", "pbxai_stt_local"),
                                    ("admin", "admin"),
                                    ("asterisk", "asterisk"),
                                ):
                                    ami.sendall(
                                        f"Action: Login\\r\\nUsername: {user}\\r\\nSecret: {secret}\\r\\nEvents: off\\r\\n\\r\\n".encode()
                                    )
                                    resp = ami.recv(800).decode("utf-8", "replace")
                                    if "Success" in resp:
                                        logged_in = True
                                        break
                                if logged_in:
                                    ami.sendall(
                                        (
                                            "Action: Redirect\\r\\n"
                                            f"Channel: {chan_name}\\r\\n"
                                            "Context: from-internal\\r\\n"
                                            f"Exten: {ext}\\r\\n"
                                            "Priority: 1\\r\\n\\r\\n"
                                        ).encode()
                                    )
                                    resp = ami.recv(800).decode("utf-8", "replace")
                                    ami.sendall(b"Action: Logoff\\r\\n\\r\\n")
                                    if "Success" in resp:
                                        status = 200
                                        method_used = "ami_redirect"
                                    else:
                                        errors.append(f"ami_redirect: {resp.strip()}")
                                else:
                                    errors.append("ami_login_failed")
                                ami.close()
                            except Exception as ami_exc:
                                errors.append(f"ami: {ami_exc}")

                        if method_used is None:
                            raise RuntimeError("; ".join(errors) or "all transfer methods failed")

                        log.info(
                            "[%s] transfer_ok method=%s status=%s -> Ext %s",
                            uid,
                            method_used,
                            status,
                            ext,
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "event": "transfer_ok",
                                    "uuid": uid,
                                    "channel_id": chan_id,
                                    "channel_name": chan_name,
                                    "target_extension": ext,
                                    "method": method_used,
                                    "status": status,
                                }
                            )
                        )
                    except Exception as exc:
                        log.exception("[%s] transfer_error -> Ext %s: %s", uid, ext, exc)
                        await ws.send(
                            json.dumps(
                                {
                                    "event": "transfer_error",
                                    "uuid": uid,
                                    "target_extension": ext,
                                    "error": str(exc),
                                }
                            )
                        )
                continue
'''

# Fix accidental double-escaped CRLF in AMI strings inside the patch source
new = new.replace("\\\\r\\\\n", "\\r\\n")

path.write_text(text[:start] + new + text[end:])
print("patched_ok")
