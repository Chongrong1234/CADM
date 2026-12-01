"""Download a file from the configured remote GPU host."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

from ssh_common import HOST, PORT, USERNAME, connect_client


def _key_path() -> str:
    configured = os.environ.get("CADM_SSH_KEY", "")
    if configured:
        return configured
    default = Path.home() / ".ssh" / "id_ed25519"
    return str(default) if default.is_file() else ""


def native_scp_download(remote_path: str, local_path: str) -> int:
    scp = shutil.which("scp.exe") or shutil.which("scp")
    if not scp:
        print("scp executable not found", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env["SSH_ASKPASS"] = str(Path(__file__).with_name("ssh_askpass.cmd"))
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env.setdefault("DISPLAY", "codex")
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    argv = [
        scp,
        "-o", "PreferredAuthentications=publickey,password",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=30",
        "-P", str(PORT),
        f"{USERNAME}@{HOST}:{remote_path}",
        local_path,
    ]
    key_path = _key_path()
    if key_path:
        argv[1:1] = ["-i", key_path]
    return subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, check=False).returncode


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: python scripts/ssh_download.py <remote> <local>", file=sys.stderr)
        return 2
    remote_path, local_path = sys.argv[1], sys.argv[2]
    has_key = bool(_key_path())
    force_paramiko = os.environ.get("CADM_SSH_FORCE_PARAMIKO", "").lower() in {
        "1", "true", "yes"
    }
    if (os.name == "nt" or has_key) and not force_paramiko:
        status = native_scp_download(remote_path, local_path)
    else:
        password = os.environ.get("CADM_SSH_PASS", "")
        if not password:
            print("CADM_SSH_PASS environment variable is empty", file=sys.stderr)
            return 2
        client = None
        try:
            client = connect_client(password)
            Path(local_path).parent.mkdir(parents=True, exist_ok=True)
            sftp = client.open_sftp()
            sftp.get(remote_path, local_path)
            sftp.close()
            status = 0
        except Exception as exc:
            print(f"download failed: {exc}", file=sys.stderr)
            status = 1
        finally:
            if client is not None:
                client.close()
    if status == 0:
        print(local_path)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
