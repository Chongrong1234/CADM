"""Execute a command on the configured remote GPU host."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from gpu_policy import bind_remote_command
from ssh_common import HOST, PORT, USERNAME, connect_client


def _key_path() -> str:
    configured = os.environ.get("CADM_SSH_KEY", "")
    if configured:
        return configured
    default = Path.home() / ".ssh" / "id_ed25519"
    return str(default) if default.is_file() else ""


def native_ssh_exec(remote_command: str, timeout: float) -> int:
    ssh = shutil.which("ssh.exe") or shutil.which("ssh")
    if not ssh:
        print("ssh executable not found", file=sys.stderr)
        return 1
    env = os.environ.copy()
    env["SSH_ASKPASS"] = str(Path(__file__).with_name("ssh_askpass.cmd"))
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env.setdefault("DISPLAY", "codex")
    argv = [
        ssh,
        "-T",
        "-o", "PreferredAuthentications=publickey,password",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=30",
        "-p", str(PORT),
        f"{USERNAME}@{HOST}",
        remote_command,
    ]
    key_path = _key_path()
    if key_path:
        argv[1:1] = ["-i", key_path]
    try:
        return subprocess.run(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        ).returncode
    except subprocess.TimeoutExpired:
        print("[ssh_exec] command timeout exceeded", file=sys.stderr)
        return 124


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python scripts/ssh_exec.py '<remote command>'", file=sys.stderr)
        return 2
    password = os.environ.get("CADM_SSH_PASS", "")
    has_key = bool(_key_path())
    if not password and not has_key:
        print("set CADM_SSH_PASS or CADM_SSH_KEY", file=sys.stderr)
        return 2
    try:
        remote_command = bind_remote_command(sys.argv[1])
    except ValueError as exc:
        print(f"[gpu_policy] {exc}", file=sys.stderr)
        return 2
    timeout = float(os.environ.get("CADM_SSH_TIMEOUT", "86400"))
    force_paramiko = os.environ.get("CADM_SSH_FORCE_PARAMIKO", "").lower() in {
        "1", "true", "yes"
    }
    if (os.name == "nt" or has_key) and not force_paramiko:
        return native_ssh_exec(remote_command, timeout)
    try:
        client = connect_client(password)
    except Exception as exc:
        print(f"ssh connect failed: {exc}", file=sys.stderr)
        return 1
    transport = client.get_transport()
    if transport is not None:
        transport.set_keepalive(30)
    try:
        _stdin, stdout, stderr = client.exec_command(remote_command, timeout=timeout)
        channel = stdout.channel
        started = time.time()
        while not channel.exit_status_ready():
            if channel.recv_ready():
                sys.stdout.buffer.write(channel.recv(65536))
                sys.stdout.buffer.flush()
            if channel.recv_stderr_ready():
                sys.stderr.buffer.write(channel.recv_stderr(65536))
                sys.stderr.buffer.flush()
            if time.time() - started > timeout:
                print("\n[ssh_exec] command timeout exceeded", file=sys.stderr)
                client.close()
                return 124
            time.sleep(0.1)
        remaining_out = stdout.read()
        remaining_err = stderr.read()
        if remaining_out:
            sys.stdout.buffer.write(remaining_out)
        if remaining_err:
            sys.stderr.buffer.write(remaining_err)
        return channel.recv_exit_status()
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
