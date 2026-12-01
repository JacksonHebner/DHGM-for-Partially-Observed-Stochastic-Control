#!/usr/bin/env python3
"""campaign_worker.py -- per-host job-queue worker daemon (stdlib only).

One per host and state directory; start it with `campaign_ctl.py start-worker
<host>` (setsid nohup).  Every cycle it

  1. re-reads slots.<host>.json and the jobs file (both live-editable),
  2. finalizes its finished jobs (done / fail markers, retry decision),
     enforces timeouts, cancels and stop requests,
  3. re-adopts claims of this host left by an earlier worker instance whose
     process is still alive, and finalizes those whose process is gone,
  4. samples GPU memory (nvidia-smi) and launches ready jobs on GPUs whose
     free memory covers gpu_mem_gib + margin (minus memory reserved for jobs it
     launched recently that may not have allocated yet).

Each job runs as `bash -c WRAPPER campaign-job:<id>:<attempt> <cmd>` in its own
session (setsid).  The tag in argv[3] lets a restarted worker recognise its
jobs in /proc, and the wrapper writes the exit code into claim_<id>/rc itself,
so results survive a worker restart.
"""

import argparse
import logging
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campaign_common as C  # noqa: E402

WRAPPER = r'''bash -c "$1"
rc=$?
printf '%s\n' "$rc" > "$CAMPAIGN_RC_FILE.tmp" && mv -f "$CAMPAIGN_RC_FILE.tmp" "$CAMPAIGN_RC_FILE"
exit $rc
'''


class Run:
    """A job attempt this worker is responsible for."""

    def __init__(self, info, popen=None):
        self.info = info            # mirrors claim_<id>/info.json
        self.popen = popen          # None for an adopted job (not our child)
        self.kill_reason = None     # cancel | timeout | stop | nolaunch | launch
        self.kill_sent = 0.0
        self.cur_gib = 0.0
        self.peak_gib = info.get('peak_gib', 0.0)

    @property
    def id(self):
        return self.info['id']


class Worker:
    def __init__(self, host, state, jobs_path):
        self.host = host
        self.st = C.State(state)
        self.jobs_path = jobs_path
        self.runs = {}
        self.slots = dict(C.DEFAULT_SLOTS)
        self.stop_mode = None       # None | exit | drain | kill
        self.gpus = None
        self.warned = set()
        self.finalized = set()      # (id, attempt) finalized by this worker instance
        self.log = logging.getLogger('campaign')

    def warn_once(self, msg):
        if msg not in self.warned:
            self.warned.add(msg)
            self.log.warning(msg)

    # ------------------------------------------------------------ singleton
    def acquire_pidfile(self):
        path = self.st.pid_path(self.host)
        for _ in range(5):
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                os.write(fd, f'{os.getpid()}\n'.encode())
                os.close(fd)
                break
            except FileExistsError:
                other = C.read_int(path)
                if other and other != os.getpid() and C.worker_alive(other, self.st.root):
                    self.log.error('refusing to start: worker already running as pid %d', other)
                    sys.exit(f'campaign_worker: already running on {self.host} as pid {other}')
                try:
                    os.unlink(path)          # stale pid file
                except FileNotFoundError:
                    pass
        else:
            sys.exit('campaign_worker: could not create pid file')
        time.sleep(1.5)                      # lose gracefully if another starter raced us
        if C.read_int(path) != os.getpid():
            sys.exit('campaign_worker: lost the pid-file race to another worker')

    def release_pidfile(self):
        path = self.st.pid_path(self.host)
        if C.read_int(path) == os.getpid():
            os.unlink(path)

    # ------------------------------------------------------------ main loop
    def run_forever(self):
        self.acquire_pidfile()
        self.log.info('worker start: pid %d host %s state %s jobs %s',
                      os.getpid(), self.host, self.st.root, self.jobs_path)
        try:
            os.unlink(self.st.stop_path(self.host))   # stale request from before we started
        except FileNotFoundError:
            pass
        while True:
            t0 = time.time()
            try:
                self.cycle()
            except Exception:
                self.log.exception('cycle failed (will retry)')
            if self.stop_mode == 'exit' or (self.stop_mode in ('drain', 'kill') and not self.runs):
                break
            while time.time() - t0 < self.slots['poll_s'] and self.stop_mode != 'exit':
                time.sleep(0.2)
        self.log.info('worker exit (%s); left running for re-adoption: %s',
                      self.stop_mode, sorted(self.runs) or 'none')
        try:
            self.heartbeat(stopped=True)
        finally:
            self.release_pidfile()

    def cycle(self):
        self.read_slots()
        self.check_stop_file()
        jobs, errors = C.load_jobs(self.jobs_path)
        for e in errors:
            self.warn_once(f'jobs file: {e}')
        self.monitor(self.st.scan(), jobs)
        self.reconcile(self.st.scan(), jobs)     # fresh: monitor may have finalized jobs
        self.sample_gpus()
        if not (self.slots['paused'] or self.stop_mode):
            self.place(self.st.scan(), jobs)
        self.heartbeat()

    def read_slots(self):
        path = self.st.slots_path(self.host)
        if not os.path.exists(path):
            C.write_json_atomic(path, C.DEFAULT_SLOTS)
            self.log.info('wrote default %s', path)
        try:
            new = C.parse_slots(C.read_json(path))
        except ValueError as e:
            self.warn_once(f'{path}: {e}; keeping previous settings')
            return
        if new != self.slots:
            changed = {k: v for k, v in new.items() if self.slots.get(k) != v}
            self.log.info('slots: %s', changed)
        self.slots = new

    def check_stop_file(self):
        path = self.st.stop_path(self.host)
        req = C.read_json(path)
        if req is None:
            return
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        mode = req.get('mode', 'exit') if isinstance(req, dict) else 'exit'
        if mode not in ('exit', 'drain', 'kill'):
            mode = 'exit'
        self.log.info('stop request: %s', mode)
        self.stop_mode = mode

    # ------------------------------------------------------------ running jobs
    def alive(self, r):
        if r.popen is not None:
            return r.popen.poll() is None
        return C.tagged_alive(r.info.get('pid'), C.job_tag(r.id, r.info['attempt']),
                              r.info.get('starttime'))

    def signal_group(self, r, sig):
        pgid = r.info.get('pgid')
        if not pgid:
            return False
        try:
            os.killpg(pgid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def kill(self, r, reason):
        r.kill_reason, r.kill_sent = reason, time.time()
        self.log.info('KILL %s attempt %d (pgid %s): %s', r.id, r.info['attempt'],
                      r.info.get('pgid'), reason)
        self.signal_group(r, signal.SIGTERM)

    def monitor(self, snap, jobs):
        now = time.time()
        for r in list(self.runs.values()):
            if not self.alive(r):
                self.finalize(r, jobs, snap)
            elif r.kill_reason is None:
                timeout_h = r.info.get('timeout_h')
                if r.id in snap.cancels:
                    self.kill(r, 'cancel')
                elif self.stop_mode == 'kill':
                    self.kill(r, 'stop')
                elif timeout_h and now - r.info['start'] > timeout_h * 3600:
                    self.kill(r, 'timeout')
            elif now - r.kill_sent > self.slots['kill_grace_s']:
                self.signal_group(r, signal.SIGKILL)

    def write_info(self, info):
        try:
            C.write_json_atomic(self.st.info_path(info['id']), info)
        except OSError as e:
            self.log.error('cannot write claim info for %s: %s', info['id'], e)

    def finalize(self, r, jobs, snap):
        """The attempt's process is gone: write done/fail marker, decide the claim's fate."""
        info, jid, att = r.info, r.id, r.info['attempt']
        self.runs.pop(jid, None)
        if (jid, att) in self.finalized:        # never write a second verdict
            return
        self.finalized.add((jid, att))
        end = time.time()
        rc = C.read_int(self.st.rc_path(jid))
        kr = r.kill_reason
        job = jobs.get(jid, {})
        outputs = job.get('outputs', info.get('outputs', []))
        max_retries = job.get('max_retries', info.get('max_retries', 2))
        log = self.st.log_path(jid, att)
        missing = [p for p in outputs if not os.path.exists(p)] if (kr is None and rc == 0) else []
        ok = kr is None and rc == 0 and not missing
        oom = (not ok) and kr is None and C.log_has_oom(log)
        if ok:
            reason = 'ok'
        elif kr == 'cancel':
            reason = 'cancelled'
        elif kr == 'stop':
            reason = 'killed by stop-worker --kill-jobs'
        elif kr == 'timeout':
            reason = f'timeout ({info.get("timeout_h")} h)'
        elif kr == 'nolaunch':
            reason = 'worker died while launching (no process found)'
        elif kr == 'launch':
            reason = 'launch failed (see log)'
        elif rc is None:
            sig = r.popen.returncode if r.popen is not None else None
            reason = 'no exit code: killed' + (f' by signal {-sig}' if sig and sig < 0 else
                                               ' or worker/host died')
        elif rc != 0:
            reason = f'exit code {rc}' + (' (CUDA OOM)' if oom else '')
        else:
            reason = 'exit 0 but missing outputs: ' + ', '.join(missing[:5])
        gpu = info.get('gpu')
        peak = max(r.peak_gib, info.get('peak_gib', 0.0))
        marker = {'id': jid, 'attempt': att, 'host': self.host, 'gpu': gpu, 'rc': rc,
                  'reason': reason, 'start': info['start'], 'end': end,
                  'start_iso': C.iso(info['start']), 'end_iso': C.iso(end),
                  'wall_s': round(end - info['start'], 1),
                  'peak_gpu_gib': round(peak, 2) if gpu is not None else None,
                  'log': log, 'adopted': r.popen is None}
        info['end'] = end
        if ok:
            C.write_json_atomic(self.st.done_path(jid), marker)
            info['state'] = 'done'                  # the claim is kept forever
            self.write_info(info)
            self.log.info('DONE %s attempt %d gpu=%s wall=%s peak=%.1fGiB', jid, att, gpu,
                          C.fmt_dur(marker['wall_s']), peak)
        else:
            prior = [f for f in self.st.scan().counted_fails(jid) if f['attempt'] != att]
            oom_free_used = sum(1 for f in prior if f.get('oom') and not f.get('burn', True))
            burn = kr not in ('cancel', 'stop', 'nolaunch') and not (
                oom and oom_free_used < C.OOM_FREE_RETRIES)
            marker.update(burn=burn, oom=oom)
            C.write_json_atomic(self.st.fail_path(jid, att), marker)
            burned = sum(1 for f in prior if f.get('burn', True)) + burn
            if kr == 'cancel' or jid in snap.cancels:
                info['state'], fate = 'cancelled', 'cancelled'
            elif kr in ('stop', 'nolaunch'):
                info['state'], fate = 'released', 'released now'
            elif burned > max_retries:
                info['state'], fate = 'failed', 'FAILED permanently'
            else:
                backoff = self.slots['retry_backoff_s'] * 2 ** min(4, max(0, burned - 1))
                info['state'], info['release_after'] = 'backoff', end + backoff
                fate = f'retry after {backoff:.0f}s'
            self.log.warning('FAIL %s attempt %d: %s; burned %d/%d retries -> %s',
                             jid, att, reason, burned, max_retries, fate)
            if info['state'] == 'released':
                self.st.release_claim(jid)
            else:
                self.write_info(info)
        if self.signal_group(r, signal.SIGKILL):    # leftovers of the job's process group
            self.log.warning('killed leftover processes of %s (pgid %s)', jid, info.get('pgid'))

    # ------------------------------------------------------------ restart safety
    def reconcile(self, snap, jobs):
        """Handle claims of this host that this worker instance does not know about."""
        now = time.time()
        for jid, info in snap.claims.items():
            if jid in self.runs or jid in snap.done:
                continue
            if info is None:            # claimant died between mkdir and writing info.json
                age = now - snap.claim_mtime.get(jid, now)
                if age > 600:
                    self.log.warning('removing claim_%s without info.json (age %ds)', jid, age)
                    self.st.release_claim(jid)
                continue
            if info.get('host') != self.host:
                continue
            state = info.get('state')
            if state in ('claimed', 'running') and (jid, info['attempt']) not in self.finalized:
                tag = C.job_tag(jid, info['attempt'])
                r = Run(info)
                if not info.get('pid'):     # died between claim and recording the pid
                    pid = C.find_tagged(tag)
                    st = C.proc_stat(pid) if pid else None
                    if st:
                        info.update(pid=pid, pgid=pid, starttime=st['starttime'], state='running')
                        self.write_info(info)
                    else:
                        r.kill_reason = 'nolaunch'
                self.runs[jid] = r
                if r.kill_reason is None and self.alive(r):
                    self.log.info('ADOPT %s attempt %d pid %d gpu=%s (running %s)', jid,
                                  info['attempt'], info['pid'], info.get('gpu'),
                                  C.fmt_dur(now - info['start']))
                else:
                    self.log.warning('%s attempt %d: process ended while unwatched (rc file %s)',
                                     jid, info['attempt'],
                                     C.read_int(self.st.rc_path(jid)) if r.kill_reason is None
                                     else 'n/a')
                    self.finalize(r, jobs, snap)
            elif state == 'backoff':
                if jid in snap.cancels:
                    info['state'] = 'cancelled'
                    self.write_info(info)
                elif now >= info.get('release_after', 0):
                    self.log.info('release %s for retry', jid)
                    self.st.release_claim(jid)

    # ------------------------------------------------------------ placement
    def sample_gpus(self):
        self.gpus = C.query_gpus()
        if self.gpus is None:
            self.warn_once('nvidia-smi --query-gpu failed; GPU jobs will not be placed')
            return
        by_sid = {r.info['pid']: r for r in self.runs.values()
                  if r.info.get('gpu') is not None and r.info.get('pid')}
        for r in by_sid.values():
            r.cur_gib = 0.0
        for pid, _uuid, mib in C.query_compute_apps() or []:
            st = C.proc_stat(pid)
            if st and st['session'] in by_sid:
                by_sid[st['session']].cur_gib += mib / 1024
        for r in by_sid.values():
            r.peak_gib = max(r.peak_gib, r.cur_gib)
            if r.peak_gib > r.info.get('peak_gib', 0.0) + 0.25:   # persist notable increases
                r.info['peak_gib'] = round(r.peak_gib, 2)
                self.write_info(r.info)

    def place(self, snap, jobs):
        s = self.slots
        ready = sorted((-j['priority'], j['line'], jid) for jid, j in jobs.items()
                       if j['machine'] in ('any', self.host) and jid not in self.runs
                       and snap.state(jid, j) == 'ready')
        if not ready:
            return
        now, window = time.time(), s['reserve_window_min'] * 60
        free, count = {}, {}
        for g in self.gpus or []:
            if g['index'] in s['gpus']:
                free[g['index']], count[g['index']] = g['free_gib'], 0
        for r in self.runs.values():
            gi = r.info.get('gpu')
            if gi in free:
                count[gi] += 1
                if window < 0 or now - r.info['start'] < window:
                    free[gi] -= max(0.0, r.info.get('gpu_mem_gib', 0.0) - r.cur_gib)
        cpu_jobs = sum(1 for r in self.runs.values() if r.info.get('gpu') is None)
        launched = 0
        for _, _, jid in ready:
            if launched >= s['max_launch_per_cycle']:
                break
            job = jobs[jid]
            if job['gpus'] == 0:
                if cpu_jobs >= s['max_cpu_jobs']:
                    continue
                gpu = None
            else:
                need = job['gpu_mem_gib'] + s['mem_margin_gib']
                fits = [g for g in free if count[g] < s['max_jobs_per_gpu'] and free[g] >= need]
                if not fits:
                    continue
                gpu = min(fits, key=lambda g: (count[g], -free[g]))
            if not self.launch(jid, job, gpu, free.get(gpu), snap):
                continue
            launched += 1
            if gpu is None:
                cpu_jobs += 1
            else:
                count[gpu] += 1
                free[gpu] -= job['gpu_mem_gib']

    def job_env(self, job, gpu, attempt):
        env = dict(os.environ)
        pybin = os.path.dirname(sys.executable)
        if pybin not in env.get('PATH', '').split(':'):
            env['PATH'] = pybin + ':' + env.get('PATH', '/usr/bin:/bin')
        n = str(job['cpu_threads'])
        env.update(OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n,
                   NUMEXPR_NUM_THREADS=n, TMPDIR=C.JOB_TMPDIR,
                   TORCHINDUCTOR_CACHE_DIR=C.JOB_INDUCTOR, PYTHONUNBUFFERED='1')
        env.update(job['env'])
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                   CAMPAIGN_JOB_ID=job['id'], CAMPAIGN_ATTEMPT=str(attempt),
                   CAMPAIGN_HOST=self.host, CAMPAIGN_STATE=self.st.root,
                   CAMPAIGN_RC_FILE=self.st.rc_path(job['id']))
        return env

    def launch(self, jid, job, gpu, free_gib, snap):
        cdir = self.st.claim_dir(jid)
        try:
            os.mkdir(cdir)                       # the atomic cross-host claim
        except FileExistsError:
            return False
        except OSError as e:
            self.warn_once(f'cannot create {cdir}: {e}')
            return False
        if os.path.exists(self.st.done_path(jid)) or os.path.exists(self.st.cancel_path(jid)):
            os.rmdir(cdir)                       # finished/cancelled meanwhile
            return False
        attempt = snap.last_attempt(jid) + 1
        while True:                              # O_EXCL: attempt numbers never collide
            log = self.st.log_path(jid, attempt)
            try:
                logf = os.fdopen(os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND,
                                         0o644), 'a')
                break
            except FileExistsError:
                attempt += 1
        now = time.time()
        info = {'id': jid, 'host': self.host, 'gpu': gpu, 'attempt': attempt, 'state': 'claimed',
                'start': now, 'start_iso': C.iso(now), 'cmd': job['cmd'], 'cwd': job['cwd'],
                'gpu_mem_gib': job['gpu_mem_gib'], 'timeout_h': job['timeout_h'],
                'outputs': job['outputs'], 'max_retries': job['max_retries'], 'log': log,
                'worker_pid': os.getpid(), 'pid': None, 'pgid': None, 'peak_gib': 0.0}
        self.write_info(info)
        with logf:
            logf.write(f'# campaign job {jid} attempt {attempt} host {self.host} gpu {gpu} '
                       f'start {C.iso(now)}\n# cwd {job["cwd"]}\n# cmd {job["cmd"]}\n')
            logf.flush()
            try:
                p = subprocess.Popen(['bash', '-c', WRAPPER, C.job_tag(jid, attempt), job['cmd']],
                                     cwd=job['cwd'], env=self.job_env(job, gpu, attempt),
                                     stdin=subprocess.DEVNULL, stdout=logf,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                logf.write(f'# launch failed: {e}\n')
                p = None
        r = Run(info, p)
        self.runs[jid] = r
        if p is None:                            # e.g. cwd missing: a burned failed attempt
            r.kill_reason = 'launch'
            self.finalize(r, {jid: job}, snap)
            return False
        st = C.proc_stat(p.pid)
        info.update(state='running', pid=p.pid, pgid=p.pid,
                    starttime=st['starttime'] if st else None)
        self.write_info(info)
        self.log.info('LAUNCH %s attempt %d gpu=%s pid %d need=%.1fGiB free=%s log=%s', jid,
                      attempt, gpu, p.pid, job['gpu_mem_gib'],
                      '-' if free_gib is None else f'{free_gib:.1f}GiB', log)
        return True

    def heartbeat(self, stopped=False):
        now = time.time()
        ours = {}
        for r in self.runs.values():
            ours.setdefault(r.info.get('gpu'), []).append(r.id)
        hb = {'host': self.host, 'pid': os.getpid(), 'time': now, 'time_iso': C.iso(now),
              'stopped': stopped, 'stop_mode': self.stop_mode, 'paused': self.slots['paused'],
              'poll_s': self.slots['poll_s'], 'jobs_file': self.jobs_path,
              'running': [{'id': r.id, 'attempt': r.info['attempt'], 'gpu': r.info.get('gpu'),
                           'pid': r.info.get('pid'), 'start': r.info['start'],
                           'cur_gib': round(r.cur_gib, 2), 'peak_gib': round(r.peak_gib, 2),
                           'adopted': r.popen is None, 'killing': r.kill_reason}
                          for r in self.runs.values()],
              'gpus': None if self.gpus is None else [
                  {'index': g['index'], 'free_gib': round(g['free_gib'], 1),
                   'total_gib': round(g['total_gib'], 1), 'allowed': g['index'] in self.slots['gpus'],
                   'ours': ours.get(g['index'], [])} for g in self.gpus]}
        C.write_json_atomic(self.st.hb_path(self.host), hb)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--host', default=C.short_host())
    ap.add_argument('--state', default=C.DEFAULT_STATE)
    ap.add_argument('--jobs', default=None, help='jobs file (default <state>/jobs.jsonl)')
    a = ap.parse_args()
    if a.host != C.short_host():
        sys.exit(f'campaign_worker: --host {a.host} but this is {C.short_host()}')
    st = C.State(a.state)
    st.ensure()
    for d in (C.JOB_TMPDIR, C.JOB_INDUCTOR):
        os.makedirs(d, exist_ok=True)
    os.environ['TMPDIR'] = C.JOB_TMPDIR
    logging.basicConfig(filename=st.worker_log(a.host), level=logging.INFO,
                        format='%(asctime)s %(levelname)s [%(process)d] %(message)s')
    w = Worker(a.host, st.root, os.path.abspath(a.jobs or st.jobs_path()))

    def on_term(signum, _frame):
        logging.getLogger('campaign').info('signal %d: exiting, jobs keep running', signum)
        w.stop_mode = 'exit'

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    w.run_forever()


if __name__ == '__main__':
    main()
