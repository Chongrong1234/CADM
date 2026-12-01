"""Upload a file to the configured remote GPU host."""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import shutil
import shlex
import subprocess
import sys

from ssh_common import HOST, PORT, USERNAME, connect_client


def _key_path() -> str:
    configured = os.environ.get("CADM_SSH_KEY", "")
    if configured:
        return configured
    default = Path.home() / ".ssh" / "id_ed25519"
    return str(default) if default.is_file() else ""


def native_scp_upload(local_path: str, remote_path: str) -> int:
    scp = shutil.which("scp.exe") or shutil.which("scp")
    if not scp:
        print("scp executable not found", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env["SSH_ASKPASS"] = str(Path(__file__).with_name("ssh_askpass.cmd"))
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env.setdefault("DISPLAY", "codex")
    argv = [
        scp,
        "-o", "PreferredAuthentications=publickey,password",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=30",
        "-P", str(PORT),
        local_path,
        f"{USERNAME}@{HOST}:{remote_path}",
    ]
    key_path = _key_path()
    if key_path:
        argv[1:1] = ["-i", key_path]
    completed = subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, check=False)
    if completed.returncode == 0:
        print(remote_path)
    return completed.returncode


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: python scripts/ssh_upload.py <local> <remote>", file=sys.stderr)
        return 2
    local_path, remote_path = sys.argv[1], sys.argv[2]
    if not Path(local_path).is_file():
        print(f"local file not found: {local_path}", file=sys.stderr)
        return 2
    password = os.environ.get("CADM_SSH_PASS", "")
    has_key = bool(_key_path())
    force_paramiko = os.environ.get("CADM_SSH_FORCE_PARAMIKO", "").lower() in {
        "1", "true", "yes"
    }
    if (os.name == "nt" or has_key) and not force_paramiko:
        return native_scp_upload(local_path, remote_path)
    if not password:
        print("CADM_SSH_PASS environment variable is empty", file=sys.stderr)
        return 2
    client = None
    try:
        client = connect_client(password)
        try:
            sftp = client.open_sftp()
            try:
                sftp.put(local_path, remote_path)
            finally:
                sftp.close()
        except Exception as sftp_exc:
            # Some short-lived session gateways expose an interactive SSH
            # shell but deliberately disable the SFTP subsystem.  Stream the
            # exact bytes through that authenticated shell instead of making
            # users fall back to an insecure or manual transfer path.
            if not client.get_transport() or not client.get_transport().is_active():
                client.close()
                client = connect_client(password)
            # ``remote_path`` always has POSIX shell semantics even when this
            # helper is launched from Windows.
            parent = str(PurePosixPath(remote_path).parent)
            command = f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(remote_path)}"
            stdin, stdout, stderr = client.exec_command(command)
            with open(local_path, "rb") as source:
                while chunk := source.read(1024 * 1024):
                    stdin.channel.sendall(chunk)
            stdin.channel.shutdown_write()
            status = stdout.channel.recv_exit_status()
            if status != 0:
                error = stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"SSH stream upload failed (after SFTP error {sftp_exc!r}): {error}"
                )
    except Exception as exc:
        print(f"upload failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            client.close()
    print(remote_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
