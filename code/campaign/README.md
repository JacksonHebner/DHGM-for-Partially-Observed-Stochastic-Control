# campaign: a job queue for GPU jobs on morph and phoenix

A stdlib-only Python job queue. One worker daemon runs on each host. Both
workers read a shared JSONL job file and share a state directory on the NFS
home. Claims are made with an atomic `mkdir`, so a job can never run twice.
GPUs are chosen by free memory (total − used from nvidia-smi), never by
utilization.

| file | what it does |
|---|---|
| `campaign_worker.py` | the per-host worker daemon (one per host and state dir) |
| `campaign_ctl.py` | start/stop workers, pause, status, log, retry, cancel, validate |
| `campaign_common.py` | shared code: job parsing, state snapshot, /proc and nvidia-smi helpers |
| `selftest.py` | end-to-end test on both hosts (about 2 minutes, roughly 1 minute of ~3 GiB GPU use) |

The default state dir is `code/run_state/rework_2026_10/queue/` and the
default jobs file is `<state>/jobs.jsonl`. You can override them with
`--state DIR` and `--jobs FILE` (put these before the subcommand).

## Quick start

```bash
cd /home/hebner/POC-Main/code/campaign
Q=/home/hebner/POC-Main/code/run_state/rework_2026_10/queue
mkdir -p $Q && $EDITOR $Q/jobs.jsonl            # one JSON job per line (see below)
python3 campaign_ctl.py validate                # ids unique, deps exist, no cycles
python3 campaign_ctl.py start-worker morph      # local: setsid nohup
python3 campaign_ctl.py start-worker phoenix    # same command, run there via ssh
python3 campaign_ctl.py status                  # add -v for done jobs and the full lists
```

You can run every command from either host. `start-worker` for the other
host goes over ssh (key `~/.ssh/id_ed25519_morph`). The worker is started as
`setsid nohup … </dev/null >>worker.<host>.log 2>&1`, so it survives the exit
of the launching shell or session. It installs nothing persistent: no cron
and no systemd units. After a reboot, run `start-worker` again.

## Job spec (`jobs.jsonl`)

Put one JSON object on each line. Blank lines and lines starting with `#` are
ignored. You may append lines while the workers run, because the file is
re-read every cycle and a half-written last line is skipped. Unknown fields
are an error, so a typo such as `"dep"` shows up in `validate` and in the
worker log.

| field | default | meaning |
|---|---|---|
| `id` | required | unique; letters, digits, `. _ -` |
| `cmd` | required | bash string |
| `cwd` | `/home/hebner/POC-Main/code` | working directory (relative `outputs` resolve against it) |
| `env` | `{}` | extra environment variables |
| `gpu_mem_gib` | 0 | peak GPU memory you expect the job to need |
| `gpus` | 1 if `gpu_mem_gib`>0 else 0 | 0 = CPU job (`CUDA_VISIBLE_DEVICES=""`), 1 = one GPU |
| `deps` | `[]` | ids that must be **done** first |
| `outputs` | `[]` | the job counts as done only if exit code is 0 **and** all of these exist |
| `machine` | `any` | `any` / `morph` / `phoenix` |
| `priority` | 0 | higher is launched first; lower jobs backfill if a higher one does not fit |
| `max_retries` | 2 | failed attempts allowed beyond the first |
| `timeout_h` | none | after this the job's process group gets SIGTERM, then SIGKILL `kill_grace_s` later |
| `cpu_threads` | 8 | sets `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS` (`env` can override) |

```json
{"id": "g2_hermite_p8", "cmd": "python run_cell.py --bench G2 --map hermite --p 8", "gpu_mem_gib": 30, "outputs": ["results/g2_hermite_p8.npz"], "priority": 5, "timeout_h": 12}
{"id": "tables", "cmd": "python paper/make_tables.py", "deps": ["g2_hermite_p8"], "machine": "morph"}
```

Every job gets these environment variables:

- From the queue: `CUDA_VISIBLE_DEVICES=<gpu>`, `CUDA_DEVICE_ORDER=PCI_BUS_ID` (so indices match nvidia-smi), `TMPDIR=/scratch/hebner/tmp`, `TORCHINDUCTOR_CACHE_DIR=/scratch/hebner/torchinductor` (both are created if missing), `PYTHONUNBUFFERED=1`, the thread variables, and `CAMPAIGN_JOB_ID`, `CAMPAIGN_ATTEMPT`, `CAMPAIGN_HOST`.
- From the environment: the worker's Python `bin` directory is added to the front of `PATH`.

Output (stdout and stderr) goes to `logs/<id>.<attempt>.log`, which starts
with a header naming the host, GPU and command.

## Per-host limits: `slots.<host>.json` (live-editable, re-read every cycle)

```json
{"gpus": [0,1,2,3], "max_jobs_per_gpu": 2, "mem_margin_gib": 4.0, "max_cpu_jobs": 4,
 "paused": false, "reserve_window_min": 15, "poll_s": 10, "retry_backoff_s": 60,
 "max_launch_per_cycle": 4, "kill_grace_s": 30}
```

A GPU job is placed on an allowed GPU when both of these hold:

- the GPU has fewer than `max_jobs_per_gpu` of our jobs;
- `free ≥ gpu_mem_gib + mem_margin_gib`.

`free` is nvidia-smi's total − used, minus the part of `gpu_mem_gib` that our
jobs younger than `reserve_window_min` have not allocated yet. Use `-1` to
reserve for a job's whole lifetime, which is useful if jobs grow late.
Among the GPUs that fit, the worker picks the one with the fewest of our jobs
and then the most free memory. If the file is missing, a default one is
written. If it cannot be parsed, the last good settings are kept and a
warning is logged.

## Control

```bash
python3 campaign_ctl.py pause all            # or: pause morph; no new launches; running jobs continue
python3 campaign_ctl.py resume all
python3 campaign_ctl.py stop-worker phoenix  # worker exits now; its jobs KEEP RUNNING and are
                                             #   re-adopted by the next start-worker (code upgrades)
python3 campaign_ctl.py stop-worker phoenix --drain      # no new launches; exit when its jobs finish
python3 campaign_ctl.py stop-worker phoenix --kill-jobs  # kill its jobs (no retry burned, claims
                                                         #   released so they can run again), then exit
python3 campaign_ctl.py status [-v]          # counts; running (host/gpu/elapsed/GPU mem/log);
                                             #   backoff; failed + last 5 log lines; blocked + which
                                             #   deps; per-host worker state and GPU free memory
python3 campaign_ctl.py log <id> [-n 50]     # tail of the latest attempt's log
python3 campaign_ctl.py cancel <id>          # kill it if running; never launch it again until retry
python3 campaign_ctl.py retry <id>           # reset its retry count (failed/cancelled -> runnable)
python3 campaign_ctl.py retry <id> --force   # also re-run a job that is already done
python3 campaign_ctl.py validate
```

The stop requests are files (`stop.<host>.json`) that the worker picks up
within one cycle, so `stop-worker` does not need ssh. If a worker hangs,
kill it by explicit PID: the PID is in `<state>/worker.<host>.pid` and the
heartbeat. Its jobs survive and are re-adopted.

## Lifecycle and state files (`<state>/`)

- `claim_<id>/` is created by an atomic `mkdir` before launch. `info.json` records host, gpu, pid, pgid, process start time, attempt, start time, command and sampled peak GPU memory.
  - The claim is **kept** when the job is done, permanently failed or cancelled. This means a stale view of the directory can never relaunch it.
  - The claim is **released** (removed) only when a retry is allowed: by the owning worker after the backoff, or by `ctl retry`.
- `done_<id>` and `fail_<id>_<attempt>` are JSON markers with:
  - exit code, reason, host, gpu, start/end, wall seconds, and peak GPU memory (sampled from `nvidia-smi --query-compute-apps` every cycle, attributed through the job's session id);
  - fail markers also have `burn` (whether the failure used up a retry) and `oom`.
- `logs/<id>.<attempt>.log`: attempt numbers are made unique with `O_EXCL` and are never reused.
- `worker.<host>.log` (worker log), `worker.<host>.json` (heartbeat each cycle: running jobs and GPU free memory), `worker.<host>.pid`.

**Retries.** A non-zero exit, a timeout, an exit 0 with missing outputs, or a
process that vanished without an exit code each burn one retry. Retries wait
`retry_backoff_s × 2^(n−1)` (capped at 16×). The following do **not** burn a
retry:

- a CUDA OOM found in the log tail (`CUDA out of memory`, `OutOfMemoryError`, …), for the first 3 OOMs of a job;
- a cancel;
- `--kill-jobs`.

**Restart safety.** Each job runs as `bash -c WRAPPER campaign-job:<id>:<attempt> <cmd>`
in its own session. The wrapper, not the worker, writes the exit code to
`claim_<id>/rc`. A restarted worker treats every `running` claim of its host
like this:

- **Adopts it** if the pid is alive, `/proc/<pid>/cmdline` argv[3] equals the tag, and the process start time matches.
- **Finalizes it** if the process is gone. With an `rc` file the result is a normal verdict. Without one it is a failed attempt ("no exit code") that is retried.

The worker is a pid-file singleton per host and state dir. It checks the
existing pid's `/proc/<pid>/cmdline` and requires argv[1] to be
`campaign_worker.py` on the same state dir. It does not use flock.

When an attempt ends, any processes still left in its process group are
killed (SIGKILL).

## Self-test

```bash
python3 selftest.py            # [--keep] keep the temp state dir, [--no-gpu] skip the GPU phase
```

The test does the following:

- creates `run_state/rework_2026_10/selftest_<stamp>/` and starts workers on both hosts against it;
- runs about 50 dummy jobs (failing, flaky, dependent, outputs-gated, OOM-printing, timing out, pinned, cancelled);
- `kill -9`s both workers and one job while they run, restarts the workers and checks re-adoption;
- checks pause and appending jobs, `--kill-jobs`, and singleton refusal;
- runs three tiny real GPU jobs: two on this host (memory-reservation check), one on the other host;
- removes all test processes and the state dir.

The last run gave 33 passed, 0 failed, in 105 s.

## Limitations

- **Big jobs can be starved.** Lower-priority jobs backfill freely, so a stream of small jobs can delay a large high-priority one indefinitely. Pause, or restrict `gpus`, to drain a GPU for it.
- **Placement is a snapshot.** Other users can grab memory after a launch. CUDA-OOM retries soften this, but nothing reserves memory against them.
- **Peak GPU memory is sampled once per `poll_s`.** Short spikes are missed, and jobs shorter than one cycle may show 0.
- **One GPU per job** (`gpus` is 0 or 1). CPU jobs are limited only by `max_cpu_jobs`, not by a thread budget.
- **A dead host blocks its own claims.** A host that is down keeps its `running` and `backoff` claims until its worker is started again. Exceptions:
  - `retry` releases a backoff claim when the owning worker is down;
  - for a host that is gone for good, remove `claim_<id>/` by hand after making sure the job is not running.
- **Leftover processes are killed.** A job that deliberately leaves background processes behind will have them killed when it ends.
- **Hosts and paths are fixed.** The hosts, ssh key and scratch paths are constants in `campaign_common.py`.
