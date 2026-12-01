#!/usr/bin/env python3
"""campaign_ctl.py -- control and monitor the campaign job queue (stdlib only).

  start-worker HOST                      start HOST's worker (setsid nohup; ssh for the other host)
  stop-worker HOST [--drain|--kill-jobs] stop HOST's worker (default: exit now, jobs keep running
                                         and are re-adopted by the next worker)
  pause HOST|all / resume HOST|all       set the paused flag in slots.<host>.json
  status [-v]                            states, running/failed/blocked jobs, per-host GPU memory
  log ID [-n N]                          tail of the latest attempt's log
  retry ID [--force]                     reset the retry counter (and --force: rerun a done job)
  cancel ID                              kill if running; never launch again (until retry)
  validate                               check the jobs file: fields, unique ids, deps, cycles
"""

import argparse
import collections
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_common as C  # noqa: E402

WORKER = os.path.join(HERE, 'campaign_worker.py')
ORDER = ('running', 'ready', 'blocked', 'backoff', 'failed', 'cancelled', 'done')


def hb_age(hb):
    return time.time() - hb['time'] if hb else None


def hb_fresh(hb):
    return bool(hb) and not hb.get('stopped') and hb_age(hb) < max(30, 3 * hb.get('poll_s', 10))


def jobs_file(a, st):
    return os.path.abspath(a.jobs) if a.jobs else st.jobs_path()


def remote_ctl(a, st, host, args, timeout=120):
    """Run this script on `host` via ssh (same NFS paths) and relay its output."""
    cmd = ' '.join(shlex.quote(x) for x in
                   [sys.executable, os.path.abspath(__file__), '--state', st.root,
                    '--jobs', jobs_file(a, st)] + args)
    r = subprocess.run(C.SSH_BASE + [C.HOSTS[host], cmd], capture_output=True, text=True,
                       timeout=timeout)
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    return r.returncode


# ------------------------------------------------------------------ workers

def cmd_start_worker(a, st):
    h = a.host
    if h != C.short_host():
        return remote_ctl(a, st, h, ['start-worker', h])
    st.ensure()
    if not os.path.exists(st.slots_path(h)):
        C.write_json_atomic(st.slots_path(h), C.DEFAULT_SLOTS)
        print(f'wrote default {st.slots_path(h)}')
    pid = C.read_int(st.pid_path(h))
    if pid and C.worker_alive(pid, st.root):
        print(f'{h}: worker already running (pid {pid})')
        return 0
    try:
        os.unlink(st.stop_path(h))
    except FileNotFoundError:
        pass
    for d in (C.JOB_TMPDIR, C.JOB_INDUCTOR):
        os.makedirs(d, exist_ok=True)
    # No shell: setsid gives the worker its own session (a terminal/session exit
    # cannot kill it) and every fd points away from the caller, so nothing keeps
    # the caller's pipes or terminal open.
    with open(st.worker_log(h), 'a') as log:
        subprocess.Popen(['setsid', 'nohup', sys.executable, WORKER, '--host', h,
                          '--state', st.root, '--jobs', jobs_file(a, st)],
                         cwd=C.CODE_DIR, stdin=subprocess.DEVNULL, stdout=log,
                         stderr=subprocess.STDOUT, close_fds=True)
    for _ in range(40):
        time.sleep(0.5)
        pid = C.read_int(st.pid_path(h))
        hb = C.read_json(st.hb_path(h))
        if pid and C.worker_alive(pid, st.root) and hb and hb.get('pid') == pid \
                and not hb.get('stopped'):
            print(f'{h}: worker started (pid {pid}); log {st.worker_log(h)}')
            return 0
    print(f'{h}: worker did not come up; tail of {st.worker_log(h)}:')
    print('\n'.join(C.tail_lines(st.worker_log(h), 10)))
    return 1


def cmd_stop_worker(a, st):
    h = a.host
    mode = 'kill' if a.kill_jobs else 'drain' if a.drain else 'exit'
    hb = C.read_json(st.hb_path(h))
    C.write_json_atomic(st.stop_path(h), {'mode': mode, 'time': time.time(),
                                          'from': C.short_host()})
    if not hb_fresh(hb):
        age = '-' if hb is None else C.fmt_dur(hb_age(hb))
        print(f'{h}: worker is not running (last heartbeat {age} ago); nothing to stop' +
              ('. Its orphaned jobs were NOT killed: start the worker (it re-adopts them),'
               ' then stop it with --kill-jobs' if mode == 'kill' and hb and hb['running'] else ''))
        return 0
    if a.no_wait:
        return 0
    if mode == 'drain':
        print(f'{h}: draining -- no new launches; worker exits after its '
              f'{len(hb["running"])} running job(s) finish')
        return 0
    old_pid, wait = hb['pid'], 60
    if mode == 'kill':
        wait += C.parse_slots(C.read_json(st.slots_path(h)) or {})['kill_grace_s']
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(1)
        hb = C.read_json(st.hb_path(h))
        if hb and hb.get('pid') == old_pid and hb.get('stopped'):
            left = [r['id'] for r in hb['running']]
            print(f'{h}: worker stopped (mode {mode}); jobs left running: {left or "none"}')
            return 0
    print(f'{h}: worker has not stopped after {wait:.0f}s; see {st.worker_log(h)}')
    return 1


def cmd_pause(a, st, paused):
    hosts = list(C.HOSTS) if a.host == 'all' else [a.host]
    for h in hosts:
        path = st.slots_path(h)
        raw = C.read_json(path) or dict(C.DEFAULT_SLOTS)
        raw['paused'] = paused
        C.write_json_atomic(path, raw)
        print(f'{h}: paused={paused}')
    return 0


# ------------------------------------------------------------------ status

def gpu_lines(h, hb):
    gpus = hb.get('gpus') if hb_fresh(hb) else None
    src = 'heartbeat'
    if gpus is None:                     # worker down: ask nvidia-smi directly
        src = 'live'
        if h == C.short_host():
            gpus = C.query_gpus()
        else:
            try:
                r = subprocess.run(C.SSH_BASE + [C.HOSTS[h], 'nvidia-smi --query-gpu=index,'
                                   'memory.total,memory.used --format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=30)
                gpus = [{'index': int(x[0]), 'total_gib': float(x[1]) / 1024,
                         'free_gib': (float(x[1]) - float(x[2])) / 1024}
                        for x in (line.split(',') for line in r.stdout.strip().splitlines())]
            except (subprocess.SubprocessError, ValueError, IndexError):
                gpus = None
    if gpus is None:
        return ['    GPUs: unavailable']
    out = []
    for g in gpus:
        note = '' if g.get('allowed', True) else '  (not in slots)'
        ours = ' ours: ' + ','.join(g['ours']) if g.get('ours') else ''
        out.append(f'    gpu{g["index"]}: free {g["free_gib"]:5.1f} / {g["total_gib"]:.0f} GiB'
                   f' [{src}]{note}{ours}')
    return out


def cmd_status(a, st):
    path = jobs_file(a, st)
    jobs, errors = C.load_jobs(path)
    snap = st.scan()
    now = time.time()
    states = {jid: snap.state(jid, j) for jid, j in jobs.items()}
    counts = collections.Counter(states.values())
    print(f'state {st.root}\njobs  {path} ({len(jobs)} jobs)')
    print('  '.join(f'{k}={counts.get(k, 0)}' for k in ORDER))
    for e in errors:
        print(f'  JOBS FILE ERROR {e}')
    hbs = {}
    print('\nHOSTS')
    for h in C.HOSTS:
        hb = hbs[h] = C.read_json(st.hb_path(h))
        if hb is None:
            print(f'  {h}: no worker heartbeat yet')
        else:
            word = ('stopped' if hb.get('stopped') else 'up' if hb_fresh(hb)
                    else f'DOWN? (no heartbeat for {C.fmt_dur(hb_age(hb))})')
            print(f'  {h}: worker {word}, pid {hb["pid"]}, paused={hb["paused"]}, '
                  f'stop_mode={hb.get("stop_mode")}, running={len(hb["running"])}')
        print('\n'.join(gpu_lines(h, hb or {})))

    def section(title, ids):
        if ids:
            print(f'\n{title} ({len(ids)})')
        return ids

    for jid in section('RUNNING', [j for j, s in states.items() if s == 'running']):
        info = snap.claims.get(jid) or {}
        h = info.get('host', '?')
        stale = '' if hb_fresh(hbs.get(h)) else '  [worker down: will be re-checked on restart]'
        live = {r['id']: r for r in (hbs.get(h) or {}).get('running', [])}.get(jid, {})
        print(f'  {jid:28s} {h:8s} gpu={info.get("gpu")} att={info.get("attempt")} '
              f'elapsed={C.fmt_dur(now - info.get("start", now))} '
              f'gpu_mem={live.get("cur_gib", 0):.1f}GiB (peak {live.get("peak_gib", 0):.1f})'
              f'{" KILLING:" + live["killing"] if live.get("killing") else ""}{stale}\n'
              f'  {"":28s} log {info.get("log")}')
    for jid in section('BACKOFF (retry pending)', [j for j, s in states.items() if s == 'backoff']):
        info = snap.claims.get(jid) or {}
        last = (snap.fails.get(jid) or [{}])[-1]
        print(f'  {jid:28s} retry in {C.fmt_dur(info.get("release_after", now) - now)} '
              f'(host {info.get("host")}); last: {last.get("reason")}')
    for jid in section('FAILED', [j for j, s in states.items() if s == 'failed']):
        last = (snap.fails.get(jid) or [{}])[-1]
        print(f'  {jid}: {len(snap.fails.get(jid, []))} attempt(s); last on {last.get("host")} '
              f'gpu={last.get("gpu")}: {last.get("reason")}\n    log {last.get("log")}')
        for line in C.tail_lines(last.get('log', ''), 5):
            print(f'    | {line}')
    section('CANCELLED', [j for j, s in states.items() if s == 'cancelled'])
    if counts.get('cancelled'):
        print('  ' + ' '.join(j for j, s in states.items() if s == 'cancelled'))
    blocked = [j for j, s in states.items() if s == 'blocked']
    for jid in section('BLOCKED', blocked)[:None if a.verbose else 30]:
        deps = [f'{d}({states.get(d, "MISSING")})' for d in jobs[jid]['deps']
                if d not in snap.done]
        dead = any(states.get(d, 'missing') in ('failed', 'cancelled', 'missing')
                   or d not in jobs for d in jobs[jid]['deps'] if d not in snap.done)
        print(f'  {jid:28s} waits for {" ".join(deps)}{"  <- CANNOT RUN" if dead else ""}')
    if len(blocked) > 30 and not a.verbose:
        print(f'  ... {len(blocked) - 30} more (-v)')
    ready = [j for j, s in states.items() if s == 'ready']
    for jid in section('READY (waiting for a slot)', ready)[:None if a.verbose else 15]:
        j = jobs[jid]
        print(f'  {jid:28s} prio={j["priority"]} machine={j["machine"]} '
              f'{"gpu " + format(j["gpu_mem_gib"], ".0f") + "GiB" if j["gpus"] else "cpu"}')
    if len(ready) > 15 and not a.verbose:
        print(f'  ... {len(ready) - 15} more (-v)')
    if a.verbose:
        for jid in section('DONE', [j for j, s in states.items() if s == 'done']):
            m = C.read_json(st.done_path(jid)) or {}
            print(f'  {jid:28s} {m.get("host")} gpu={m.get("gpu")} att={m.get("attempt")} '
                  f'wall={C.fmt_dur(m.get("wall_s", 0))} peak={m.get("peak_gpu_gib")}GiB')
    orphans = sorted((set(snap.claims) | snap.done) - set(jobs))
    if orphans:
        print(f'\nNOT IN JOBS FILE but have claims/markers: {" ".join(orphans)}')
    return 0


def cmd_log(a, st):
    snap = st.scan()
    att = snap.last_attempt(a.id)
    path = st.log_path(a.id, att)
    print(f'== {path}')
    print('\n'.join(C.tail_lines(path, a.n)))
    return 0


# ------------------------------------------------------------------ job control

def cmd_retry(a, st):
    jobs, _ = C.load_jobs(jobs_file(a, st))
    snap = st.scan()
    jid = a.id
    state = snap.state(jid, jobs.get(jid))
    if state == 'running':
        print(f'{jid} is running; cancel it first')
        return 1
    if state == 'done' and not a.force:
        print(f'{jid} is done; use --force to run it again')
        return 1
    C.write_json_atomic(st.reset_path(jid), {'base': snap.last_attempt(jid), 'time': time.time()})
    for p in [st.cancel_path(jid)] + ([st.done_path(jid)] if state == 'done' else []):
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass
    owner = (snap.claims.get(jid) or {}).get('host')
    owner_down = state == 'backoff' and not hb_fresh(C.read_json(st.hb_path(owner)))
    if state in ('failed', 'cancelled', 'done') or owner_down:
        st.release_claim(jid)        # terminal claim, or its owning worker is down: no race
    print(f'{jid}: retry counter reset (was {state})' +
          ('; the owning worker releases the claim when its backoff ends'
           if state == 'backoff' and not owner_down else ''))
    return 0


def cmd_cancel(a, st):
    jobs, _ = C.load_jobs(jobs_file(a, st))
    snap = st.scan()
    jid = a.id
    state = snap.state(jid, jobs.get(jid))
    if state == 'done':
        print(f'{jid} is already done')
        return 1
    C.write_json_atomic(st.cancel_path(jid), {'time': time.time(), 'from': C.short_host()})
    if jid not in snap.claims:
        try:
            os.mkdir(st.claim_dir(jid))     # block any future launch
            C.write_json_atomic(st.info_path(jid), {'id': jid, 'host': '-', 'state': 'cancelled',
                                                    'time': time.time()})
        except FileExistsError:
            state = 'running'               # claimed just now; its worker will kill it
    print(f'{jid}: cancelled' + (' -- the owning worker kills it within one cycle'
                                  if state == 'running' else ''))
    return 0


def find_cycle(jobs):
    color = dict.fromkeys(jobs, 0)          # 0 new, 1 on stack, 2 finished
    for root in jobs:
        if color[root]:
            continue
        color[root] = 1
        stack = [(root, iter(jobs[root]['deps']))]
        while stack:
            node, it = stack[-1]
            for d in it:
                if d not in jobs:
                    continue
                if color[d] == 1:
                    path = [n for n, _ in stack]
                    return path[path.index(d):] + [d]
                if color[d] == 0:
                    color[d] = 1
                    stack.append((d, iter(jobs[d]['deps'])))
                    break
            else:
                color[node] = 2
                stack.pop()
    return None


def cmd_validate(a, st):
    path = jobs_file(a, st)
    jobs, errors = C.load_jobs(path, strict=True)
    warnings = []
    for jid, j in jobs.items():
        for d in j['deps']:
            if d not in jobs:
                errors.append(f'{jid}: unknown dep {d!r}')
        if not os.path.isdir(j['cwd']):
            warnings.append(f'{jid}: cwd {j["cwd"]} does not exist')
    cyc = find_cycle(jobs)
    if cyc:
        errors.append('dependency cycle: ' + ' -> '.join(cyc))
    gpu = [j for j in jobs.values() if j['gpus']]
    by_machine = collections.Counter(j['machine'] for j in jobs.values())
    print(f'{path}: {len(jobs)} jobs ({len(gpu)} GPU, {len(jobs) - len(gpu)} CPU; '
          f'machines {dict(by_machine)}; total declared GPU mem '
          f'{sum(j["gpu_mem_gib"] for j in gpu):.0f} GiB)')
    for w in warnings:
        print(f'  warning: {w}')
    for e in errors:
        print(f'  ERROR: {e}')
    print('OK' if not errors else f'{len(errors)} error(s)')
    return 1 if errors else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--state', default=C.DEFAULT_STATE, help='shared state dir (default %(default)s)')
    ap.add_argument('--jobs', default=None, help='jobs file (default <state>/jobs.jsonl)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('start-worker')
    p.add_argument('host', choices=list(C.HOSTS))
    p = sub.add_parser('stop-worker')
    p.add_argument('host', choices=list(C.HOSTS))
    g = p.add_mutually_exclusive_group()
    g.add_argument('--kill-jobs', action='store_true', help='kill its running jobs (no retry burned)')
    g.add_argument('--drain', action='store_true', help='exit after its running jobs finish')
    p.add_argument('--no-wait', action='store_true')
    for name in ('pause', 'resume'):
        sub.add_parser(name).add_argument('host', choices=list(C.HOSTS) + ['all'])
    sub.add_parser('status').add_argument('-v', '--verbose', action='store_true')
    p = sub.add_parser('log')
    p.add_argument('id')
    p.add_argument('-n', type=int, default=30)
    p = sub.add_parser('retry')
    p.add_argument('id')
    p.add_argument('--force', action='store_true', help='also rerun a done job')
    sub.add_parser('cancel').add_argument('id')
    sub.add_parser('validate')
    a = ap.parse_args()
    st = C.State(a.state)
    if a.cmd not in ('validate', 'start-worker') and not os.path.isdir(st.root):
        sys.exit(f'no state directory {st.root}')
    fn = {'start-worker': cmd_start_worker, 'stop-worker': cmd_stop_worker,
          'pause': lambda a, st: cmd_pause(a, st, True),
          'resume': lambda a, st: cmd_pause(a, st, False),
          'status': cmd_status, 'log': cmd_log, 'retry': cmd_retry, 'cancel': cmd_cancel,
          'validate': cmd_validate}[a.cmd]
    sys.exit(fn(a, st))


if __name__ == '__main__':
    main()
