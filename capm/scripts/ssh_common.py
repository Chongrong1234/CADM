"""Shared SSH settings for the CAPM remote GPU helpers.

Credentials intentionally stay outside the repository.  Public connection
settings have working defaults and can be overridden with ``CADM_SSH_*``
environment variables.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import paramiko


HOST = os.environ.get("CADM_SSH_HOST", "frp-box.com")
PORT = int(os.environ.get("CADM_SSH_PORT", "35578"))
USERNAME = os.environ.get("CADM_SSH_USER", "dynasty")


def connect_client(password: str, timeout: float = 30) -> paramiko.SSHClient:
    """Connect with Paramiko on platforms where native OpenSSH is not used."""

    import paramiko

    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(
            HOST,
            port=PORT,
            username=USERNAME,
            password=password,
            look_for_keys=False,
            allow_agent=False,
            timeout=timeout,
            banner_timeout=timeout,
            auth_timeout=timeout,
        )
        return client
    except paramiko.AuthenticationException as exc:
        client.close()
        raise paramiko.AuthenticationException(
            "password authentication rejected; verify CADM_SSH_PASS and CADM_SSH_USER"
        ) from exc
