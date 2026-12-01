# Remote GPU access

The helpers in `scripts/ssh_*.py` reuse the SSH endpoint previously used by
TTD. Authentication remains in the user's SSH key or environment and is never
stored in this repository.

Default public settings:

- host: `frp-box.com`
- port: `35578`
- user: `dynasty`
- visible GPU: selected from the idle GPUs at launch time

From the `capm/` directory on Windows:

```powershell
# Connectivity and GPU smoke test.
python scripts/ssh_exec.py 'hostname; nvidia-smi --query-gpu=index,name --format=csv,noheader'

# Use every currently idle GPU for a DDP command.
$env:CADM_REMOTE_GPU = 'all'
python scripts/ssh_exec.py 'cd /path/to/CADM-main/capm && tmux new-session -d -s capm-run "<command>"'

# Transfer an individual file.
python scripts/ssh_upload.py .\config\methods\capm.yaml /remote/path/capm.yaml
python scripts/ssh_download.py /remote/path/result.json .\tmp_remote\result.json
```

The remote repository path is deliberately not hard-coded because this host
does not currently contain a CADM checkout. Create or upload the checkout to an
approved path first, then use that explicit path in remote commands.

Optional environment variables:

| Variable | Purpose |
| --- | --- |
| `CADM_SSH_HOST` | Override the SSH host |
| `CADM_SSH_PORT` | Override the SSH port |
| `CADM_SSH_USER` | Override the SSH user |
| `CADM_SSH_KEY` | Override the private-key path |
| `CADM_SSH_PASS` | Password fallback; never put it in the repository |
| `CADM_SSH_TIMEOUT` | Remote command timeout in seconds |
| `CADM_REMOTE_GPU` | `auto` (default: one idle GPU), `all`, or an explicit list such as `0`, `1`, or `0,1`; explicit selections are also checked |
| `CADM_GPU_MAX_MEMORY_MB` | Maximum used memory for an idle GPU; default `1024` MiB |
| `CADM_GPU_MAX_UTIL` | Maximum utilization for an idle GPU; default `10` percent |

Key-based authentication uses the system OpenSSH client on Windows and Linux.
On Linux, password-only fallback uses optional `paramiko`. Keep `.env`,
`.ssh/`, private keys, and generated transfer files outside version control.
