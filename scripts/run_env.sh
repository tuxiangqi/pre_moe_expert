#!/usr/bin/env bash
# Shared helper to resolve canonical host IP and git commit tag across Slurm and standalone nodes.

detect_host_ip() {
    if [[ -n "${RUN_HOST_IP:-}" ]]; then
        printf '%s\n' "$RUN_HOST_IP"
        return
    fi
    local host submit_host ips ip
    host=$(hostname 2>/dev/null || echo "")
    submit_host=${SLURM_SUBMIT_HOST:-}
    ips=" $(hostname -I 2>/dev/null || true) "

    if [[ "$ips" == *" 192.168.77.1 "* || "$host" == ccnl-mgmt* || "$submit_host" == ccnl-mgmt* ]]; then
        printf '192.168.77.1\n'
        return
    fi
    if [[ "$ips" == *" 192.168.81.13 "* || "$host" == ccnl13a* || "$submit_host" == ccnl13a* ]]; then
        printf '192.168.81.13\n'
        return
    fi
    if [[ -n "${SLURM_JOB_ID:-}" && -d /cognitive_comp ]]; then
        printf '192.168.77.1\n'
        return
    fi

    for ip in $ips; do
        if [[ "$ip" == 192.168.* || "$ip" == 10.* ]]; then
            printf '%s\n' "$ip"
            return
        fi
    done
    for ip in $ips; do
        if [[ "$ip" != 127.* && "$ip" != 172.17.* ]]; then
            printf '%s\n' "$ip"
            return
        fi
    done
    printf '%s\n' "${host%%.*}"
}

detect_git_tag() {
    if [[ -n "${RUN_GIT_TAG:-}" ]]; then
        printf '%s\n' "$RUN_GIT_TAG"
        return
    fi
    local repo_root=${1:-.}
    local short dirty
    short=$(git -C "$repo_root" rev-parse --short=7 HEAD 2>/dev/null || true)
    if [[ -z "$short" ]]; then
        printf 'nogit\n'
        return
    fi
    dirty=$(git -C "$repo_root" status --porcelain --untracked-files=no 2>/dev/null || true)
    if [[ -n "$dirty" ]]; then
        printf '%s-dirty\n' "$short"
    else
        printf '%s\n' "$short"
    fi
}

write_group_run_meta() {
    local out_dir=$1
    shift
    local py_bin=".venv/bin/python"
    [[ -x "$py_bin" ]] || py_bin="python3"
    "$py_bin" - "$out_dir" "$@" <<'PY'
import json
import sys
from moe_prediction.run_info import write_run_meta

out_dir = sys.argv[1]
predictions = sys.argv[2:]
write_run_meta(out_dir, extra={'predictions': predictions})
PY
}
