"""Detect machine IP and git revision for collision-free cross-machine run directories."""
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cmd(args, cwd=None):
    try:
        out = subprocess.run(
            args,
            cwd=cwd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.stdout.strip()
    except Exception:
        return ''


def detect_host_ip():
    """Return canonical machine IP (192.168.77.1 on Slurm cluster, 192.168.81.13 on 4090 node)."""
    override = os.environ.get('RUN_HOST_IP', '').strip()
    if override:
        return override

    hostname = socket.gethostname()
    submit_host = os.environ.get('SLURM_SUBMIT_HOST', '')
    ips = _run_cmd(['hostname', '-I']).split()

    if '192.168.77.1' in ips or hostname.startswith('ccnl-mgmt') or submit_host.startswith('ccnl-mgmt'):
        return '192.168.77.1'
    if '192.168.81.13' in ips or hostname.startswith('ccnl13a') or submit_host.startswith('ccnl13a'):
        return '192.168.81.13'
    if os.environ.get('SLURM_JOB_ID') and Path('/cognitive_comp').exists():
        return '192.168.77.1'

    for ip in ips:
        if ip.startswith('192.168.') or ip.startswith('10.'):
            return ip
    for ip in ips:
        if not ip.startswith(('127.', '172.17.')):
            return ip
    return hostname.split('.')[0] or 'unknown'


def detect_git_info(repo_root=REPO_ROOT):
    """Return dict with short git_tag (with -dirty if modified), full commit, branch, and dirty flag."""
    commit = _run_cmd(['git', 'rev-parse', 'HEAD'], cwd=repo_root)
    short = _run_cmd(['git', 'rev-parse', '--short=7', 'HEAD'], cwd=repo_root)
    branch = _run_cmd(['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=repo_root)
    status = _run_cmd(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=repo_root)
    dirty = bool(status)

    env_tag = os.environ.get('RUN_GIT_TAG', '').strip()
    if env_tag:
        git_tag = env_tag
    elif short:
        git_tag = f'{short}-dirty' if dirty else short
    else:
        git_tag = 'nogit'

    return {
        'git_tag': git_tag,
        'git_commit': commit or None,
        'git_branch': branch or None,
        'git_dirty': dirty,
    }


def format_run_suffix(repo_root=REPO_ROOT):
    return f'{detect_host_ip()}_{detect_git_info(repo_root)["git_tag"]}'


def default_output_dir(base_output_dir, repo_root=REPO_ROOT):
    """Append timestamp, host IP, and git tag to a default output_dir such as runs/P1."""
    base = Path(base_output_dir)
    stamp = os.environ.get('RUN_TIMESTAMP') or datetime.now().strftime('%Y%m%d_%H%M%S')
    job_id = os.environ.get('SLURM_JOB_ID', '').strip()
    run_id = job_id if job_id else stamp
    return str(base.parent / f'{base.name}_{run_id}_{format_run_suffix(repo_root)}')


def write_run_meta(output_dir, extra=None, repo_root=REPO_ROOT):
    """Write or update run_meta.json in output_dir without clobbering original started_at."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / 'run_meta.json'
    existing = {}
    if meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text())
        except Exception:
            existing = {}

    now = datetime.now().astimezone().isoformat(timespec='seconds')
    info = {
        'host_ip': detect_host_ip(),
        'hostname': socket.gethostname(),
        'submit_host': os.environ.get('SLURM_SUBMIT_HOST') or None,
        'slurm_job_id': os.environ.get('SLURM_JOB_ID') or None,
        **detect_git_info(repo_root),
        'output_dir': str(out),
        'started_at': existing.get('started_at', now),
        'updated_at': now,
    }
    if extra:
        info.update(extra)
    tmp = meta_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(meta_path)
    return info
