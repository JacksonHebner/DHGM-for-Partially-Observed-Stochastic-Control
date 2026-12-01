"""Shared code for the campaign job queue (stdlib only).

Paths and defaults, job-file parsing, a snapshot of the shared NFS state
directory, and small /proc and nvidia-smi helpers.  Used by
campaign_worker.py, campaign_ctl.py and selftest.py.

State directory layout (all on the shared NFS home):
  jobs.jsonl                 job specs, one JSON object per line (appendable)
  slots.<host>.json          live-editable per-host limits (see DEFAULT_SLOTS)
  claim_<id>/info.json       atomic-mkdir claim + attempt metadata; kept for
                             done/failed/cancelled jobs, released (removed)
                             only when a retry is allowed
  claim_<id>/rc              exit code, written by the job wrapper itself
  done_<id>                  success marker (JSON)
  fail_<id>_<attempt>        failed-attempt marker (JSON)
  cancel_<id>, reset_<id>    written by campaign_ctl.py cancel / retry
  logs/<id>.<attempt>.log    job stdout+stderr
  worker.<host>.{pid,json,log}  singleton pid file, heartbeat, worker log
  stop.<host>.json           stop request for that host's worker
"""

import json
import os
import re
import shutil
import socket
import subprocess
import time

CODE_DIR = '/home/hebner/POC-Main/code'
DEFAULT_STATE = os.path.join(CODE_DIR, 'run_state/rework_2026_10/queue')
HOSTS = {'morph': 'morph.maths.ox.ac.uk', 'phoenix': 'phoenix.maths.ox.ac.uk'}
SSH_BASE = ['ssh', '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes',
            '-o', 'ConnectTimeout=20', '-i', os.path.expanduser('~/.ssh/id_ed25519_morph')]
JOB_TMPDIR = '/scratch/hebner/tmp'
JOB_INDUCTOR = '/scratch/hebner/torchinductor'

DEFAULT_SLOTS = {
    'gpus': [0, 1, 2, 3],       # GPU indices (nvidia-smi / PCI order) this host may use
    'max_jobs_per_gpu': 2,      # concurrent campaign jobs per GPU
    'mem_margin_gib': 4.0,      # free memory required on top of a job's gpu_mem_gib
    'max_cpu_jobs': 4,          # concurrent gpus=0 jobs
    'paused': False,            # True: launch nothing new; running jobs continue
    'reserve_window_min': 15,   # count the not-yet-allocated part of gpu_mem_gib for
                                # our jobs younger than this (-1: for the whole run)
    'poll_s': 10,               # worker cycle period (s)
    'retry_backoff_s': 60,      # delay before a retry; doubles per burned retry (max 16x)
    'max_launch_per_cycle': 4,
    'kill_grace_s': 30,         # SIGTERM -> SIGKILL delay (timeout / cancel / stop)
}

OOM_FREE_RETRIES = 3            # CUDA-OOM failures that do not burn a retry
OOM_PATTERNS = ('cuda out of memory', 'outofmemoryerror', 'cuda error: out of memory',
                'cublas_status_alloc_failed', 'cudaerrormemoryallocation')
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
JOB_DEFAULTS = {'cwd': CODE_DIR, 'env': {}, 'gpu_mem_gib': 0.0, 'gpus': None, 'deps': [],
                'outputs': [], 'machine': 'any', 'priority': 0, 'max_retries': 2,
                'timeout_h': None, 'cpu_threads': 8}


def short_host():
    return socket.gethostname().split('.')[0]


def iso(t):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))


def fmt_dur(s):
    s = int(max(0, s))
    return f'{s // 3600}h{s % 3600 // 60:02d}m' if s >= 3600 else f'{s // 60}m{s % 60:02d}s'


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json_atomic(path, obj):
    d, b = os.path.split(path)
    tmp = os.path.join(d, f'.tmp.{b}.{socket.gethostname()}.{os.getpid()}')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write('\n')
    os.replace(tmp, path)


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- job file

def normalize_job(raw):
    """Validate one job dict and fill defaults; raises ValueError."""
    if not isinstance(raw, dict):
        raise ValueError('job is not a JSON object')
    unknown = sorted(set(raw) - set(JOB_DEFAULTS) - {'id', 'cmd'})
    if unknown:
        raise ValueError(f'unknown field(s) {unknown}')
    job = dict(JOB_DEFAULTS)
    job.update(raw)
    jid = job.get('id')
    if not isinstance(jid, str) or not ID_RE.match(jid):
        raise ValueError(f'bad id {jid!r} (allowed: letters, digits, . _ -)')
    if not isinstance(job.get('cmd'), str) or not job['cmd'].strip():
        raise ValueError(f'{jid}: cmd must be a non-empty string')
    job['cwd'] = os.path.expanduser(str(job['cwd']))
    if not isinstance(job['env'], dict):
        raise ValueError(f'{jid}: env must be an object')
    job['env'] = {str(k): str(v) for k, v in job['env'].items()}
    try:
        job['gpu_mem_gib'] = float(job['gpu_mem_gib'])
        job['gpus'] = (1 if job['gpu_mem_gib'] > 0 else 0) if job['gpus'] is None else int(job['gpus'])
        job['priority'] = int(job['priority'])
        job['max_retries'] = int(job['max_retries'])
        job['cpu_threads'] = int(job['cpu_threads'])
        if job['timeout_h'] is not None:
            job['timeout_h'] = float(job['timeout_h'])
    except (TypeError, ValueError) as e:
        raise ValueError(f'{jid}: bad numeric field ({e})')
    if job['gpus'] not in (0, 1):
        raise ValueError(f'{jid}: gpus must be 0 or 1')
    if job['gpu_mem_gib'] < 0 or (job['gpus'] == 0 and job['gpu_mem_gib'] > 0):
        raise ValueError(f'{jid}: gpu_mem_gib must be >= 0, and 0 when gpus=0')
    for k in ('deps', 'outputs'):
        if not isinstance(job[k], list) or not all(isinstance(x, str) for x in job[k]):
            raise ValueError(f'{jid}: {k} must be a list of strings')
    job['outputs'] = [os.path.join(job['cwd'], os.path.expanduser(p)) for p in job['outputs']]
    if job['machine'] not in ('any',) + tuple(HOSTS):
        raise ValueError(f'{jid}: machine must be any|' + '|'.join(HOSTS))
    if job['max_retries'] < 0 or job['cpu_threads'] < 1:
        raise ValueError(f'{jid}: max_retries must be >= 0 and cpu_threads >= 1')
    if job['timeout_h'] is not None and job['timeout_h'] <= 0:
        raise ValueError(f'{jid}: timeout_h must be > 0')
    return job


def load_jobs(path, strict=False):
    """Return ({id: job} in file order, [error strings]).

    Blank lines and lines starting with '#' are ignored.  An unparsable final
    line without a trailing newline is treated as an append in progress and
    skipped silently unless strict=True.
    """
    jobs, errors = {}, []
    try:
        with open(path) as f:
            text = f.read()
    except OSError as e:
        return jobs, [f'cannot read jobs file {path}: {e}']
    lines = text.split('\n')
    for n, line in enumerate(lines, 1):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        try:
            job = normalize_job(json.loads(s))
        except ValueError as e:
            if not strict and n == len(lines) and not text.endswith('\n'):
                continue
            errors.append(f'line {n}: {e}')
            continue
        if job['id'] in jobs:
            errors.append(f'line {n}: duplicate id {job["id"]} (first definition kept)')
            continue
        job['line'] = n
        jobs[job['id']] = job
    return jobs, errors


def parse_slots(raw):
    """Merge a slots dict over DEFAULT_SLOTS with type checks; raises ValueError."""
    if not isinstance(raw, dict):
        raise ValueError('slots file is not a JSON object')
    s = dict(DEFAULT_SLOTS)
    s.update(raw)
    try:
        s['gpus'] = [int(g) for g in s['gpus']]
        for k in ('max_jobs_per_gpu', 'max_cpu_jobs', 'max_launch_per_cycle'):
            s[k] = int(s[k])
        for k in ('mem_margin_gib', 'reserve_window_min', 'poll_s', 'retry_backoff_s', 'kill_grace_s'):
            s[k] = float(s[k])
        s['paused'] = bool(s['paused'])
    except (TypeError, ValueError) as e:
        raise ValueError(f'bad slots value: {e}')
    s['poll_s'] = max(0.5, s['poll_s'])
    return s


# ---------------------------------------------------------------- state dir

class Snap:
    """One listing of the state directory."""

    def __init__(self):
        self.done = set()
        self.claims = {}        # id -> info dict, or None if info.json not written yet
        self.claim_mtime = {}
        self.fails = {}         # id -> [fail marker dicts] sorted by attempt
        self.cancels = set()
        self.resets = {}        # id -> attempts at or below this number no longer count

    def counted_fails(self, jid):
        base = self.resets.get(jid, 0)
        return [f for f in self.fails.get(jid, []) if f['attempt'] > base]

    def burned(self, jid):
        return sum(1 for f in self.counted_fails(jid) if f.get('burn', True))

    def last_attempt(self, jid):
        atts = [f['attempt'] for f in self.fails.get(jid, [])]
        info = self.claims.get(jid)
        if info and info.get('attempt'):
            atts.append(info['attempt'])
        return max(atts, default=self.resets.get(jid, 0))

    def state(self, jid, job=None):
        """done | running | backoff | failed | cancelled | blocked | ready."""
        if jid in self.done:
            return 'done'
        if jid in self.claims:
            info = self.claims[jid]
            s = 'claimed' if info is None else info.get('state', 'claimed')
            if s in ('claimed', 'running'):
                return 'running'
            return 'cancelled' if jid in self.cancels else s
        if jid in self.cancels:
            return 'cancelled'
        if job is not None:
            if self.burned(jid) > job['max_retries']:
                return 'failed'
            if any(d not in self.done for d in job['deps']):
                return 'blocked'
        return 'ready'


class State:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.logs = os.path.join(self.root, 'logs')
        self._fail_cache = {}

    def p(self, name):
        return os.path.join(self.root, name)

    def ensure(self):
        os.makedirs(self.logs, exist_ok=True)

    def claim_dir(self, jid):
        return self.p(f'claim_{jid}')

    def info_path(self, jid):
        return os.path.join(self.claim_dir(jid), 'info.json')

    def rc_path(self, jid):
        return os.path.join(self.claim_dir(jid), 'rc')

    def done_path(self, jid):
        return self.p(f'done_{jid}')

    def fail_path(self, jid, att):
        return self.p(f'fail_{jid}_{att}')

    def cancel_path(self, jid):
        return self.p(f'cancel_{jid}')

    def reset_path(self, jid):
        return self.p(f'reset_{jid}')

    def log_path(self, jid, att):
        return os.path.join(self.logs, f'{jid}.{att}.log')

    def slots_path(self, host):
        return self.p(f'slots.{host}.json')

    def pid_path(self, host):
        return self.p(f'worker.{host}.pid')

    def hb_path(self, host):
        return self.p(f'worker.{host}.json')

    def stop_path(self, host):
        return self.p(f'stop.{host}.json')

    def worker_log(self, host):
        return self.p(f'worker.{host}.log')

    def jobs_path(self):
        return self.p('jobs.jsonl')

    def _fail_marker(self, name):
        m = self._fail_cache.get(name)
        if m is None:
            m = read_json(self.p(name))
            if isinstance(m, dict):     # markers are immutable once written
                self._fail_cache[name] = m
        return m

    def scan(self):
        s = Snap()
        for name in os.listdir(self.root):
            if name.startswith('done_'):
                s.done.add(name[5:])
            elif name.startswith('claim_'):
                s.claims[name[6:]] = None
            elif name.startswith('fail_'):
                jid, _, att = name[5:].rpartition('_')
                m = self._fail_marker(name) if att.isdigit() else None
                if isinstance(m, dict):
                    m = dict(m, attempt=int(att))
                    s.fails.setdefault(jid, []).append(m)
            elif name.startswith('cancel_'):
                s.cancels.add(name[7:])
            elif name.startswith('reset_'):
                r = read_json(self.p(name))
                s.resets[name[6:]] = int(r.get('base', 0)) if isinstance(r, dict) else 0
        for jid in s.claims:
            if jid in s.done:
                s.claims[jid] = {'state': 'done'}   # skip reading info of finished jobs
                continue
            s.claims[jid] = read_json(self.info_path(jid))
            if s.claims[jid] is None:
                try:
                    s.claim_mtime[jid] = os.stat(self.claim_dir(jid)).st_mtime
                except OSError:
                    pass
        for lst in s.fails.values():
            lst.sort(key=lambda f: f['attempt'])
        return s

    def release_claim(self, jid):
        """Remove claim_<id> (rename first, so the removal itself is atomic)."""
        trash = self.p('trash')
        os.makedirs(trash, exist_ok=True)
        dst = os.path.join(trash, f'claim_{jid}.{short_host()}.{os.getpid()}.{time.time_ns()}')
        try:
            os.rename(self.claim_dir(jid), dst)
        except FileNotFoundError:
            return False
        shutil.rmtree(dst, ignore_errors=True)
        return True


# ---------------------------------------------------------------- processes

def job_tag(jid, attempt):
    """argv[3] of a job's wrapper process: bash -c WRAPPER <tag> <cmd>."""
    return f'campaign-job:{jid}:{attempt}'


def proc_argv(pid):
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            data = f.read()
    except OSError:
        return []
    return [a.decode(errors='replace') for a in data.split(b'\0')[:-1]]


def proc_stat(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            data = f.read()
    except OSError:
        return None
    rest = data[data.rindex(')') + 2:].split()     # rest[i] is field i+3 of proc(5)
    return {'state': rest[0], 'ppid': int(rest[1]), 'pgrp': int(rest[2]),
            'session': int(rest[3]), 'starttime': int(rest[19])}


def tagged_alive(pid, tag, starttime=None):
    """True if pid is a live (non-zombie) job wrapper carrying this tag."""
    if not pid:
        return False
    st = proc_stat(pid)
    if st is None or st['state'] in ('Z', 'X'):
        return False
    if starttime is not None and st['starttime'] != starttime:
        return False
    argv = proc_argv(pid)
    return len(argv) >= 4 and os.path.basename(argv[0]) == 'bash' and argv[3] == tag


def find_tagged(tag):
    for name in os.listdir('/proc'):
        if name.isdigit() and tagged_alive(int(name), tag):
            return int(name)
    return None


def worker_alive(pid, state_root):
    """True if pid runs campaign_worker.py (argv[1], not a mere mention) on this state dir."""
    argv = proc_argv(pid) if pid else []
    if len(argv) < 2 or 'python' not in os.path.basename(argv[0]):
        return False
    if os.path.basename(argv[1]) != 'campaign_worker.py':
        return False
    st = DEFAULT_STATE
    for i, a in enumerate(argv):
        if a == '--state' and i + 1 < len(argv):
            st = argv[i + 1]
        elif a.startswith('--state='):
            st = a.split('=', 1)[1]
    return os.path.realpath(st) == os.path.realpath(state_root)


# ---------------------------------------------------------------- GPUs and logs

def _smi(query):
    try:
        out = subprocess.run(['nvidia-smi', f'--query-{query}', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [[x.strip() for x in line.split(',')] for line in out.strip().splitlines() if line.strip()]


def query_gpus():
    """[{index, uuid, total_gib, used_gib, free_gib}] or None if nvidia-smi fails."""
    rows = _smi('gpu=index,uuid,memory.total,memory.used')
    if rows is None:
        return None
    gpus = []
    for r in rows:
        try:
            tot, used = float(r[2]) / 1024, float(r[3]) / 1024
            gpus.append({'index': int(r[0]), 'uuid': r[1], 'total_gib': tot,
                         'used_gib': used, 'free_gib': tot - used})
        except (ValueError, IndexError):
            continue
    return gpus


def query_compute_apps():
    """[(pid, gpu_uuid, used_mib)] for all processes on all GPUs, or None."""
    rows = _smi('compute-apps=pid,gpu_uuid,used_memory')
    if rows is None:
        return None
    apps = []
    for r in rows:
        try:
            apps.append((int(r[0]), r[1], float(r[2])))
        except (ValueError, IndexError):
            continue
    return apps


def read_tail(path, max_bytes=32768):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - max_bytes))
            return f.read().decode(errors='replace')
    except OSError:
        return ''


def tail_lines(path, n=5):
    return read_tail(path).splitlines()[-n:]


def log_has_oom(path):
    text = read_tail(path).lower()
    return any(p in text for p in OOM_PATTERNS)
