"""Select idle remote GPUs for commands launched through SSH."""
from __future__ import annotations

import os
import re


PROJECT = "CADM/CAPM"
_ASSIGNMENT = re.compile(
    r"(?:^|[;&|\s])(?:export\s+)?CUDA_VISIBLE_DEVICES\s*=\s*['\"]?([^'\"\s;&|]+)"
)
_GPU_LIST = re.compile(r"\d+(?:,\d+)*")


def configured_gpus() -> str:
    """Return ``auto``, ``all``, or an explicitly requested GPU list."""

    value = os.environ.get("CADM_REMOTE_GPU", "auto").strip().lower()
    if value not in {"auto", "all"} and not _GPU_LIST.fullmatch(value):
        raise ValueError(
            "CADM_REMOTE_GPU must be auto, all, or a comma-separated list of GPU indices"
        )
    return value


def _idle_threshold(name: str, default: int) -> int:
    value = os.environ.get(name, str(default))
    if not value.isdigit():
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def bind_remote_command(command: str) -> str:
    """Check availability, then bind a remote command to idle GPU(s)."""

    # Long-running jobs occupy their GPU, but monitoring commands must still be
    # able to inspect tmux, logs, processes, and artifacts.  This opt-in escape
    # hatch is intentionally explicit and is only used for read-only checks;
    # normal project commands continue to require an idle GPU.
    allow_busy_readonly = os.environ.get("CADM_REMOTE_ALLOW_BUSY", "").lower() in {
        "1", "true", "yes"
    }
    if allow_busy_readonly:
        return f"set -eu\n{command}"

    requested = configured_gpus()
    values = _ASSIGNMENT.findall(command)
    if values and requested in {"auto", "all"}:
        requested = values[0]
    conflicts = [value for value in values if value != requested]
    if conflicts:
        raise ValueError(
            f"{PROJECT} requested CUDA_VISIBLE_DEVICES={requested}; "
            f"conflicting value(s): {', '.join(conflicts)}"
        )
    max_memory = _idle_threshold("CADM_GPU_MAX_MEMORY_MB", 1024)
    max_util = _idle_threshold("CADM_GPU_MAX_UTIL", 10)
    requested_literal = requested
    return f"""
set -eu
cadm_gpu_snapshot="$(nvidia-smi --query-gpu=uuid,index,memory.used,utilization.gpu --format=csv,noheader,nounits)"
cadm_busy_uuids="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits 2>/dev/null || true)"
cadm_idle_gpus="$(printf '%s\n' "$cadm_gpu_snapshot" | awk -F, -v busy="$cadm_busy_uuids" -v max_mem={max_memory} -v max_util={max_util} '{{gsub(/ /, "", $1); gsub(/ /, "", $2); gsub(/ /, "", $3); gsub(/ /, "", $4); if (index(busy, $1) == 0 && ($3 + 0) <= max_mem && ($4 + 0) <= max_util) print $2}}')"
cadm_requested='{requested_literal}'
if [ "$cadm_requested" = auto ]; then
    cadm_selected="$(printf '%s\n' "$cadm_idle_gpus" | awk 'NF {{print; exit}}')"
elif [ "$cadm_requested" = all ]; then
    cadm_selected="$(printf '%s\n' "$cadm_idle_gpus" | awk 'NF' | paste -sd, -)"
else
    cadm_selected="$cadm_requested"
    for cadm_gpu in $(printf '%s' "$cadm_selected" | tr ',' ' '); do
        if ! printf '%s\n' "$cadm_idle_gpus" | grep -qx "$cadm_gpu"; then
            printf 'requested GPU %s is not idle\n%s\n' "$cadm_gpu" "$cadm_gpu_snapshot" >&2
            exit 75
        fi
    done
fi
if [ -z "$cadm_selected" ]; then
    printf 'no idle GPU is available\n%s\n' "$cadm_gpu_snapshot" >&2
    exit 75
fi
export CUDA_VISIBLE_DEVICES="$cadm_selected"
export CADM_PROJECT_GPU_INDICES="$cadm_selected"
{command}
""".strip()
