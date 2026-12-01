#!/usr/bin/env python3
"""selftest.py -- end-to-end test of the campaign queue on morph AND phoenix.

Run on morph:  python3 selftest.py [--keep] [--no-gpu]

Uses a throw-away state dir on the shared NFS (run_state/rework_2026_10/
selftest_<stamp>/), starts a worker on both hosts against it, and checks:
no job runs twice, deps respected, retries / backoff, outputs gating, CUDA-OOM
retries that do not burn, timeout, machine pinning, cancel, worker kill -9 +
restart re-adopts running jobs (and detects a job that died meanwhile),
singleton refusal, pause + append, stop-worker --kill-jobs, and (unless
--no-gpu) one small real GPU job per host plus a memory-reservation check.
Everything (workers, jobs, state dir) is removed afterwards unless --keep.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import campaign_common as C  # noqa: E402

ME = C.short_host()
OTHER = [h for h in C.HOSTS if h != ME][0]

JOBSIM = r'''#!/bin/bash
# jobsim.sh WORK ID SECONDS MODE -- dummy job; records start/end in WORK/runs/
work=$1 id=$2 secs=$3 mode=${4:-ok}
rec=$work/runs/$id.$CAMPAIGN_ATTEMPT.$(hostname -s).$$
echo "start $(date +%s.%N) $(hostname -s) gpu=$CUDA_VISIBLE_DEVICES threads=$OMP_NUM_THREADS tmp=$TMPDIR" > $rec
if [ "$mode" = crashy ] && [ "$CAMPAIGN_ATTEMPT" != 1 ]; then secs=1; fi
sleep $secs
case $mode in
  fail) echo "end $(date +%s.%N) rc=3" >> $rec; exit 3;;
  flaky) if [ ! -e $work/flag.$id ]; then touch $work/flag.$id; echo "end $(date +%s.%N) rc=1" >> $rec; exit 1; fi;;
  oom) n=$(ls $work/flag.$id.* 2>/dev/null | wc -l)
       if [ $n -lt 2 ]; then touch $work/flag.$id.$n
         echo "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB"
         echo "end $(date +%s.%N) rc=1" >> $rec; exit 1; fi;;
  out) touch $work/out.$id;;
  out2) if [ -e $work/flag.$id ]; then touch $work/out.$id; else touch $work/flag.$id; fi;;
esac
echo "end $(date +%s.%N) rc=0" >> $rec
'''

GPUJOB = r'''import os, time, torch
print('CUDA_VISIBLE_DEVICES', os.environ.get('CUDA_VISIBLE_DEVICES'), 'device_count',
      torch.cuda.device_count(), torch.cuda.get_device_name(0), flush=True)
x = torch.randn(4096, 4096, device='cuda')
print('sum', (x @ x).sum().item(), flush=True)
hold = torch.empty(2 * 2**30, dtype=torch.uint8, device='cuda')   # ~2 GiB for the sampler to see
print('ALLOCATED', flush=True)
time.sleep(15)
print('max_memory_allocated_gib %.2f' % (torch.cuda.max_memory_allocated() / 2**30))
print('TMPDIR', os.environ['TMPDIR'], 'TORCHINDUCTOR_CACHE_DIR', os.environ['TORCHINDUCTOR_CACHE_DIR'])
'''


# ------------------------------------------------------------------ probes (run on either host)

def probe_main(args):
    mode = args[0]
    if mode == 'alive':                  # alive PID TAG
        out = {'alive': C.tagged_alive(int(args[1]), args[2])}
    elif mode == 'gpu':                  # gpu SID: GPU memory of processes in that session
        idx = {g['uuid']: g['index'] for g in C.query_gpus() or []}
        use = {}
        for pid, uuid, mib in C.query_compute_apps() or []:
            st = C.proc_stat(pid)
            if st and st['session'] == int(args[1]):
                use[idx.get(uuid)] = use.get(idx.get(uuid), 0) + mib
        out = {'gpus': use}
    elif mode == 'procs':                # procs QUEUE: workers on QUEUE + every job process
        want = f'CAMPAIGN_STATE={args[1]}'.encode()   # (jobs and all their children carry it)
        pids = []
        for name in os.listdir('/proc'):
            if not name.isdigit() or int(name) == os.getpid():
                continue
            try:
                with open(f'/proc/{name}/environ', 'rb') as f:
                    env = f.read().split(b'\0')
            except OSError:
                continue
            if C.worker_alive(int(name), args[1]) or want in env:
                pids.append([int(name), ' '.join(C.proc_argv(int(name)))[:160]])
        out = {'pids': pids}
    elif mode == 'kill':                 # kill PID...: explicit pids only
        n = 0
        for p in args[1:]:
            try:
                os.kill(int(p), signal.SIGKILL)
                n += 1
            except OSError:
                pass
        out = {'killed': n}
    print(json.dumps(out))


# ------------------------------------------------------------------ test harness

class Test:
    def __init__(self, root):
        self.root, self.stamp = root, os.path.basename(root)
        self.q, self.work = os.path.join(root, 'queue'), os.path.join(root, 'work')
        self.st = C.State(self.q)
        self.jobs_path = self.st.jobs_path()
        self.failures, self.passes = [], 0
        for d in (self.q, os.path.join(self.work, 'runs')):
            os.makedirs(d)
        with open(os.path.join(self.work, 'jobsim.sh'), 'w') as f:
            f.write(JOBSIM)
        with open(os.path.join(self.work, 'gpujob.py'), 'w') as f:
            f.write(GPUJOB)
        open(self.jobs_path, 'w').close()

    def check(self, cond, msg):
        print(('  PASS ' if cond else '  FAIL ') + msg, flush=True)
        if cond:
            self.passes += 1
        else:
            self.failures.append(msg)

    def sh(self, host, cmd, timeout=90):
        argv = ['bash', '-c', cmd] if host == ME else C.SSH_BASE + [C.HOSTS[host], cmd]
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)

    def probe(self, host, *args):
        r = self.sh(host, ' '.join(shlex.quote(str(x)) for x in
                                   [sys.executable, os.path.abspath(__file__), '--probe', *args]))
        return json.loads(r.stdout.strip().splitlines()[-1])

    def ctl(self, *args):
        r = subprocess.run([sys.executable, os.path.join(HERE, 'campaign_ctl.py'), '--state', self.q]
                           + list(args), capture_output=True, text=True, timeout=300)
        out = (r.stdout + r.stderr).strip()
        if args[0] != 'status':
            print('  $ ctl ' + ' '.join(args) + '\n    ' + out.replace('\n', '\n    '), flush=True)
        return r.returncode, out

    def job(self, jid, secs=2, mode='ok', **kw):
        return dict(id=jid, cmd=f'/bin/bash {self.work}/jobsim.sh {self.work} {jid} {secs} {mode}', **kw)

    def add_jobs(self, jobs):
        with open(self.jobs_path, 'a') as f:
            for j in jobs:
                f.write(json.dumps(j) + '\n')

    def slots(self, host, **kw):
        path = self.st.slots_path(host)
        s = C.read_json(path) or dict(C.DEFAULT_SLOTS)
        s.update(kw)
        C.write_json_atomic(path, s)

    def states(self):
        jobs, _ = C.load_jobs(self.jobs_path)
        snap = self.st.scan()
        return {jid: snap.state(jid, j) for jid, j in jobs.items()}

    def wait(self, pred, timeout, what):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if pred():
                print(f'  .. {what}: after {time.time() - t0:.0f}s', flush=True)
                return True
            time.sleep(1)
        print(f'  .. TIMEOUT waiting for {what} ({timeout}s)', flush=True)
        return False

    def all_settled(self, ids):
        s = self.states()
        return all(s.get(j) in ('done', 'failed', 'cancelled') or
                   (s.get(j) == 'blocked' and j == 'fail_child') for j in ids)

    def runs(self):
        """Parse work/runs/<id>.<att>.<host>.<pid> records into {id: [run]}."""
        out = {}
        for name in os.listdir(os.path.join(self.work, 'runs')):
            jid, att, host, _pid = name.rsplit('.', 3)
            run = {'att': int(att), 'host': host, 'start': None, 'end': None, 'rc': None, 'env': {}}
            for ln in open(os.path.join(self.work, 'runs', name)).read().splitlines():
                p = ln.split()
                if p and p[0] == 'start':
                    run['start'] = float(p[1])
                    run['env'] = dict(x.split('=', 1) for x in p[3:])
                elif p and p[0] == 'end':
                    run['end'], run['rc'] = float(p[1]), int(p[2].split('=')[1])
            if run['end'] is None:   # killed: the fail marker's end is an upper bound
                m = C.read_json(self.st.fail_path(jid, att)) or {}
                run['end'] = m.get('end', time.time())
            out.setdefault(jid, []).append(run)
        return out

    def worker_pid(self, host):
        return C.read_int(self.st.pid_path(host))

    def kill9_worker(self, host):
        pid = self.worker_pid(host)
        print(f'  kill -9 worker on {host} (pid {pid})', flush=True)
        self.probe(host, 'kill', pid)

    def leftovers(self):
        return {h: self.probe(h, 'procs', self.q)['pids'] for h in C.HOSTS}


# ------------------------------------------------------------------ phases

def phase1(t):
    print('\n== phase 1: CPU jobs on both hosts (contention, deps, retries, outputs, OOM, '
          'timeout, pinning, cancel, kill -9 + re-adopt)', flush=True)
    for h in C.HOSTS:
        t.slots(h, gpus=[], max_cpu_jobs=6, poll_s=1, retry_backoff_s=2, kill_grace_s=5)
    J, w = t.job, t.work
    jobs = ([J(f'ind{i:02d}', 2, priority=i % 3) for i in range(16)] + [
        J('ch_a', 2), J('ch_b', 2, deps=['ch_a']), J('ch_c', 1, deps=['ch_b']),
        J('dm_top', 1), J('dm_l', 2, deps=['dm_top']), J('dm_r', 3, deps=['dm_top']),
        J('dm_bot', 1, deps=['dm_l', 'dm_r']),
        J('fail_hard', 1, 'fail', max_retries=2), J('fail_child', 1, deps=['fail_hard']),
        J('flaky', 1, 'flaky', max_retries=1),
        J('oom', 1, 'oom', max_retries=0),
        J('out_ok', 1, 'out', outputs=[f'{w}/out.out_ok']),
        J('out_missing', 1, 'ok', outputs=[f'{w}/out.out_missing'], max_retries=1),
        J('out_2nd', 1, 'out2', outputs=[f'{w}/out.out_2nd'], max_retries=1),
        J('timeout', 600, timeout_h=6 / 3600, max_retries=0),
        J('pin_m', 1, machine='morph'), J('pin_p', 1, machine='phoenix'),
        J('cancel_me', 300, priority=5)]
        + [J(f'adopt_m{i}', 25, machine='morph', priority=10) for i in range(2)]
        + [J(f'adopt_p{i}', 25, machine='phoenix', priority=10) for i in range(2)]
        + [J('crash_m', 30, 'crashy', machine='morph', max_retries=1, priority=10)])
    t.add_jobs(jobs)
    ids = [j['id'] for j in jobs]
    rc, out = t.ctl('validate')
    t.check(rc == 0, 'validate accepts the test jobs file')
    for h in C.HOSTS:
        t.ctl('start-worker', h)
    rc, out = t.ctl('start-worker', ME)
    t.check('already running' in out, 'start-worker refuses a second worker (pid-file singleton)')
    r = subprocess.run([sys.executable, os.path.join(HERE, 'campaign_worker.py'), '--host', ME,
                        '--state', t.q], capture_output=True, text=True, timeout=30)
    t.check(r.returncode != 0 and 'already running' in r.stderr,
            'a directly started duplicate worker exits ("already running")')

    long_ids = ['adopt_m0', 'adopt_m1', 'adopt_p0', 'adopt_p1', 'crash_m', 'cancel_me']
    t.wait(lambda: all(t.states()[j] == 'running' for j in long_ids), 60, 'long jobs running')
    t.ctl('cancel', 'cancel_me')
    t.wait(lambda: t.states()['cancel_me'] == 'cancelled', 20, 'cancel_me cancelled')

    snap = t.st.scan()
    adopt_info = {j: snap.claims[j] for j in long_ids[:4]}
    for h in C.HOSTS:
        t.kill9_worker(h)
    crash = snap.claims['crash_m']
    print(f'  kill -9 job crash_m process group {crash["pgid"]} while no worker watches', flush=True)
    if C.tagged_alive(crash['pid'], C.job_tag('crash_m', crash['attempt'])):
        os.killpg(crash['pgid'], signal.SIGKILL)
    time.sleep(3)
    alive = [t.probe(i['host'], 'alive', i['pid'], C.job_tag(j, i['attempt']))['alive']
             for j, i in adopt_info.items()]
    t.check(all(alive), f'jobs survive worker kill -9 (alive: {alive})')
    for h in C.HOSTS:
        t.ctl('start-worker', h)
    t.wait(lambda: t.all_settled(ids), 240, 'phase-1 jobs settled')

    s, runs = t.states(), t.runs()
    want = {j: 'done' for j in ids}
    want.update(fail_hard='failed', out_missing='failed', timeout='failed', fail_child='blocked',
                cancel_me='cancelled')
    bad = {j: (s.get(j), v) for j, v in want.items() if s.get(j) != v}
    t.check(not bad, f'final states as expected {bad if bad else ""}')
    nruns = {j: 1 for j in ids}
    nruns.update(fail_hard=3, flaky=2, oom=3, out_missing=2, out_2nd=2, crash_m=2, fail_child=0)
    bad = {j: (len(runs.get(j, [])), n) for j, n in nruns.items() if len(runs.get(j, [])) != n}
    t.check(not bad, f'every job ran exactly the expected number of times {bad if bad else ""}')
    overlaps = [j for j, rs in runs.items() for a in rs for b in rs
                if a is not b and a['start'] < b['end'] and b['start'] < a['end']]
    t.check(not overlaps, f'no two attempts of one job overlapped in time {overlaps}')
    atts_ok = all(sorted(r['att'] for r in rs) == list(range(1, len(rs) + 1)) for rs in runs.values())
    t.check(atts_ok, 'attempt numbers are 1..n without gaps or duplicates')
    jobs_by_id = {j['id']: j for j in jobs}
    dep_bad = []
    for j in ids:
        for d in jobs_by_id[j].get('deps', []):
            ok_end = max((r['end'] for r in runs.get(d, []) if r['rc'] == 0), default=None)
            for r in runs.get(j, []):
                if ok_end is None or r['start'] < ok_end - 0.5:
                    dep_bad.append((j, d))
    t.check(not dep_bad, f'every job started only after its deps succeeded {dep_bad}')
    hosts = {h: sum(1 for j in ids if j.startswith('ind') and runs[j][0]['host'] == h) for h in C.HOSTS}
    t.check(all(hosts.values()), f'independent jobs were spread over both hosts {hosts}')
    pins = {j: runs[j][0]['host'] for j in ('pin_m', 'pin_p', 'adopt_m0', 'adopt_m1', 'adopt_p0',
                                              'adopt_p1')}
    t.check(all(h[0] == j.split('_')[1][0] for j, h in pins.items()), f'machine pinning {pins}')
    env = runs['ind00'][0]['env']
    t.check(env.get('gpu') == '' and env.get('threads') == '8' and env.get('tmp') == C.JOB_TMPDIR,
            f'CPU job env: CUDA_VISIBLE_DEVICES empty, 8 threads, TMPDIR scratch {env}')
    logs = {h: open(t.st.worker_log(h)).read() for h in C.HOSTS}
    adopted = [j for j in long_ids[:4]
               if f'ADOPT {j} ' in logs['morph' if j.startswith('adopt_m') else 'phoenix']]
    dm = {j: C.read_json(t.st.done_path(j)) or {} for j in long_ids[:4]}
    t.check(len(adopted) == 4 and all(m.get('adopted') and m.get('attempt') == 1 for m in dm.values()),
            f're-adopted after restart and finished once, attempt 1: {adopted}')
    f1 = C.read_json(t.st.fail_path('crash_m', 1)) or {}
    d2 = C.read_json(t.st.done_path('crash_m')) or {}
    t.check('no exit code' in f1.get('reason', '') and d2.get('attempt') == 2,
            f'job killed while unwatched -> detected as failed attempt, retried: {f1.get("reason")}')
    oom = [C.read_json(t.st.fail_path('oom', a)) or {} for a in (1, 2)]
    t.check(all(m.get('oom') and not m.get('burn') for m in oom) and
            (C.read_json(t.st.done_path('oom')) or {}).get('attempt') == 3,
            'CUDA OOM failures retried without burning retries (max_retries=0, done at attempt 3)')
    to = C.read_json(t.st.fail_path('timeout', 1)) or {}
    t.check('timeout' in to.get('reason', '') and to.get('wall_s', 99) < 20,
            f'timeout_h enforced: {to.get("reason")} after {to.get("wall_s")}s')
    om = C.read_json(t.st.fail_path('out_missing', 2)) or {}
    t.check('missing outputs' in om.get('reason', '') and om.get('rc') == 0,
            'exit 0 without declared outputs counts as failure')
    rc, out = t.ctl('status')
    t.check('fail_child' in out and 'CANNOT RUN' in out and 'exit code 3' in out,
            'status shows failed job reasons/log tail and blocked deps')
    print('\n'.join('    ' + ln for ln in out.splitlines()[:12]))


def phase2(t):
    print('\n== phase 2: pause, append jobs while running, resume', flush=True)
    t.ctl('pause', 'all')
    t.wait(lambda: all((C.read_json(t.st.hb_path(h)) or {}).get('paused') for h in C.HOSTS), 30,
           'both workers report paused')
    late = [t.job(f'late{i}', 1) for i in range(6)]
    t.add_jobs(late)
    time.sleep(6)
    s = t.states()
    t.check(all(s[j['id']] == 'ready' for j in late) and
            not any(f.startswith('late') for f in os.listdir(os.path.join(t.work, 'runs'))),
            'paused workers launch nothing (appended jobs stay ready for 6 s)')
    t.ctl('resume', 'all')
    ok = t.wait(lambda: all(t.states()[j['id']] == 'done' for j in late), 60, 'appended jobs done')
    t.check(ok, 'after resume the appended jobs run to completion')


def phase3(t):
    print('\n== phase 3: real GPU jobs (one per host) + memory reservation', flush=True)
    gpus = C.query_gpus()
    best = max(gpus, key=lambda g: g['free_gib'])
    F, margin = best['free_gib'], 4.0
    big = round(0.6 * F - margin, 1)           # one fits, two do not (until the first ends)
    print(f'  {ME}: gpu{best["index"]} free {F:.1f} GiB -> two jobs declaring {big} GiB each,'
          f' max_jobs_per_gpu=2', flush=True)
    t.slots(ME, gpus=[best['index']], max_jobs_per_gpu=2, mem_margin_gib=margin,
            reserve_window_min=15)
    t.slots(OTHER, gpus=[0, 1, 2, 3], max_jobs_per_gpu=1, mem_margin_gib=margin)
    cmd = f'python {t.work}/gpujob.py'
    gj = [dict(id='gpu_a', cmd=cmd, gpus=1, gpu_mem_gib=big, machine=ME, priority=1),
          dict(id='gpu_b', cmd=cmd, gpus=1, gpu_mem_gib=big, machine=ME),
          dict(id='gpu_o', cmd=cmd, gpus=1, gpu_mem_gib=3, machine=OTHER)]
    t.add_jobs(gj)
    seen = {}

    def probe_running():
        snap = t.st.scan()
        for j in ('gpu_a', 'gpu_o'):
            info = snap.claims.get(j) or {}
            if j not in seen and info.get('pid') and 'ALLOCATED' in C.read_tail(info['log']):
                seen[j] = (info['gpu'], t.probe(info['host'], 'gpu', info['pid'])['gpus'])
        return len(seen) == 2

    t.wait(probe_running, 120, 'both GPU jobs allocated memory')
    t.wait(lambda: all(t.states()[j['id']] in ('done', 'failed') for j in gj), 180, 'GPU jobs done')
    s = t.states()
    t.check(all(s[j['id']] == 'done' for j in gj), f'GPU jobs done {[s[j["id"]] for j in gj]}')
    for j, (gpu, use) in seen.items():
        on = {int(k): v for k, v in use.items() if k is not None and k != 'null'}
        t.check(list(on) == [gpu] and on[gpu] > 2000,
                f'{j}: process memory sits on physical gpu{gpu} only ({on} MiB via nvidia-smi)')
    for j in gj:
        m = C.read_json(t.st.done_path(j['id'])) or {}
        log = C.read_tail(m.get('log', ''))
        t.check(f'CUDA_VISIBLE_DEVICES {m.get("gpu")} device_count 1' in log and
                f'TMPDIR {C.JOB_TMPDIR} TORCHINDUCTOR_CACHE_DIR {C.JOB_INDUCTOR}' in log,
                f'{j["id"]} on {m.get("host")}: CUDA_VISIBLE_DEVICES={m.get("gpu")}, one device, '
                'scratch TMPDIR/inductor dir')
        t.check((m.get('peak_gpu_gib') or 0) > 2.0,
                f'{j["id"]}: sampled peak GPU memory {m.get("peak_gpu_gib")} GiB recorded in done marker')
    a, b = (C.read_json(t.st.done_path(j)) or {} for j in ('gpu_a', 'gpu_b'))
    t.check(b.get('start', 0) >= a.get('end', 1e18) - 0.5,
            'reservation: 2nd big job waited for the 1st although it had not allocated '
            f'its declared memory (a ends {a.get("end_iso")}, b starts {b.get("start_iso")})')


def phase4(t):
    print('\n== phase 4: stop-worker --kill-jobs (no retry burned), restart relaunches', flush=True)
    for h in C.HOSTS:
        t.slots(h, gpus=[])
    t.add_jobs([t.job('killme', 300, 'crashy', machine='morph', max_retries=0)])
    t.wait(lambda: t.states()['killme'] == 'running', 30, 'killme running')
    info = t.st.scan().claims['killme']
    t.ctl('stop-worker', 'morph', '--kill-jobs')
    f = C.read_json(t.st.fail_path('killme', 1)) or {}
    t.check('stop-worker' in f.get('reason', '') and f.get('burn') is False and
            t.states()['killme'] == 'ready' and
            not t.probe('morph', 'alive', info['pid'], C.job_tag('killme', 1))['alive'],
            '--kill-jobs killed the job, recorded a non-burning failure, released the claim')
    t.ctl('start-worker', 'morph')
    ok = t.wait(lambda: t.states()['killme'] == 'done', 60, 'killme relaunched and done')
    t.check(ok and (C.read_json(t.st.done_path('killme')) or {}).get('attempt') == 2,
            'after restart the killed job ran again (attempt 2) despite max_retries=0')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', action='store_true', help='keep the test state dir')
    ap.add_argument('--no-gpu', action='store_true')
    ap.add_argument('--probe', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.probe:
        return probe_main(a.probe)
    root = os.path.join(C.CODE_DIR, 'run_state/rework_2026_10', f'selftest_{time.strftime("%Y%m%d_%H%M%S")}')
    t = Test(root)
    print(f'test root {root}', flush=True)
    t0 = time.time()
    try:
        phase1(t)
        phase2(t)
        if not a.no_gpu:
            phase3(t)
        phase4(t)
    except Exception as e:          # report, then clean up
        import traceback
        traceback.print_exc()
        t.failures.append(f'exception: {e!r}')
    finally:
        print('\n== cleanup', flush=True)
        for h in C.HOSTS:
            t.ctl('stop-worker', h, '--kill-jobs')
        left = t.leftovers()
        for h, pids in left.items():
            if pids:
                print(f'  leftover processes on {h}: {pids}; killing by pid')
                t.probe(h, 'kill', *[p for p, _ in pids])
        left = t.leftovers()
        t.check(not any(left.values()), f'no test processes left on either host {left}')
        if not a.keep:
            import shutil
            shutil.rmtree(root, ignore_errors=True)
            print(f'  removed {root}')
    print(f'\n{t.passes} passed, {len(t.failures)} failed in {time.time() - t0:.0f}s')
    for f in t.failures:
        print(f'  FAILED: {f}')
    return 1 if t.failures else 0


if __name__ == '__main__':
    sys.exit(main())
