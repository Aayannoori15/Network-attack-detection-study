"""Build a tiny zip that imitates the AIT V2.0 layout.

Used by the tests so scripts/extract_ait.py can be verified without
downloading the real 6.6 GB archive.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

TESTBED = "russellmitchell"


def _auth_lines():
    """Jan 20 is BEFORE the simulation window, Jan 21 is inside it."""
    lines = []
    for h in (8, 9):  # before the window -> must be trimmed away
        lines.append(f"Jan 20 {h:02d}:00:00 intranet sshd[101]: Connection closed by 10.0.0.5")
    for m in range(6):  # inside the window -> must be kept
        lines.append(
            f"Jan 21 10:{m:02d}:00 intranet sshd[20{m}]: "
            f"Accepted password for user{m} from 192.168.10.{m} port 4433 ssh2"
        )
    lines.append("Jan 21 10:30:00 intranet sshd[999]: Failed password for root from 203.0.113.7 port 1 ssh2")
    return lines


def _syslog_lines(host: str):
    return [
        f"Jan 21 10:0{i}:00 {host} systemd[1]: Started Session {i} of user svc."
        for i in range(5)
    ]


def _access_lines():
    return [
        f'192.168.10.{i} - - [21/Jan/2022:10:0{i}:00 +0000] "GET /index.html HTTP/1.1" 200 1043'
        for i in range(4)
    ]


def _error_lines():
    return [
        f"[Fri Jan 21 10:0{i}:00.123456 2022] [php:error] [pid 1{i}] script not found"
        for i in range(3)
    ]


def make_fake_ait_zip(path: Path) -> Path:
    """Write the fake archive to `path` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    auth = _auth_lines()

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def w(name: str, lines):
            zf.writestr(f"{TESTBED}/{name}", "\n".join(lines) + "\n")

        # --- logs we want ---------------------------------------------
        w("gather/intranet_server/logs/auth.log", auth)
        w("gather/intranet_server/logs/syslog", _syslog_lines("intranet"))
        w("gather/intranet_server/logs/apache2/intranet-access.log", _access_lines())
        w("gather/intranet_server/logs/apache2/intranet-error.log", _error_lines())
        w("gather/inet-firewall/logs/syslog", _syslog_lines("firewall"))
        w("gather/mail/logs/auth.log", auth[:4])

        # auditd writes the time as an epoch inside "audit(...)", a third
        # timestamp format the loader has to cope with.
        w(
            "gather/intranet_server/logs/audit/audit.log",
            [
                # 1642723741 = 2022-01-21 00:09:01 UTC, inside the window.
                f"type=USER_ACCT msg=audit({1642723741 + i}.072:37{i}): pid=101 uid=0 "
                f"msg='op=PAM:accounting acct=\"root\" res=success'"
                for i in range(3)
            ],
        )

        # --- things that must be SKIPPED ------------------------------
        zf.writestr(f"{TESTBED}/gather/intranet_server/traffic.pcap", b"\x00" * 200_000)
        zf.writestr(f"{TESTBED}/gather/intranet_server/logs/suricata/eve.json", "{}\n")
        zf.writestr(f"{TESTBED}/gather/intranet_server/logs/audit/audit.rules", "-w /etc\n")
        zf.writestr(f"{TESTBED}/rules/some_rule.yml", "rule: x\n")

        # --- labels (JSON lines, refer to lines by number) ------------
        # line 1 is in the trimmed-away part, line 9 (the Failed password)
        # is inside the window -> after trimming it becomes line 7.
        zf.writestr(
            f"{TESTBED}/labels/intranet_server/logs/auth.log",
            "\n".join(
                [
                    json.dumps({"line": 1, "labels": ["attacker_vpn"], "rules": {}}),
                    json.dumps({"line": 9, "labels": ["attacker_ssh_bruteforce"], "rules": {}}),
                ]
            )
            + "\n",
        )
        zf.writestr(
            f"{TESTBED}/labels/inet-firewall/logs/syslog",
            json.dumps({"line": 3, "labels": ["attacker_scan"], "rules": {}}) + "\n",
        )

        # --- config (same paths the real archive uses) ----------------
        zf.writestr(
            f"{TESTBED}/processing/config/servers.yaml",
            "servers:\n  - name: intranet_server\n  - name: inet-firewall\n  - name: mail\n",
        )
        zf.writestr(
            f"{TESTBED}/dataset.yaml",
            "simulation:\n"
            "  start_time: 2022-01-21 00:00:00\n"
            "  end_time: 2022-01-22 00:00:00\n",
        )
    return path


if __name__ == "__main__":
    out = make_fake_ait_zip(Path("data/cache/fake_ait.zip"))
    print("wrote", out, out.stat().st_size, "bytes")
