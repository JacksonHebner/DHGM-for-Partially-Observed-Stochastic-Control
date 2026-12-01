r"""Every result key, macro and table body of the paper, from the saved results.

Usage (from code/paper/):
  python make_tables.py              # complete campaign: every key must resolve
  python make_tables.py --partial    # write what exists; list the missing keys
                                     # and the artifacts they wait for
  python make_tables.py --list       # every key/macro the paper uses, with its
                                     # source artifact and status (writes nothing)
Options: -v (print every written value), --code DIR, --paper DIR (also the
environment variables DHGM_CODE_DIR, DHGM_PAPER_DIR; the figure scripts read
the same variables, so a synthetic results tree can be rendered into a scratch
copy of the paper).

Writes, under paper_poc_revised/:
* tables_poc.tex -- \newcommand{\BENCH...}{...} for the \BENCH macros the paper
  uses and \defres{key}{value} for the keys it reads through \res{key}.  Only
  the names that the source uses (the main .tex, comments stripped) are
  written; a used name without a producer is an error in both
  modes, and in the default mode so is a used name whose artifact is missing.
* tables/*.tex -- the booktabs bodies wrapped by the paper's floats
  (acc_uncontrolled, acc_g2, acc_g3, g_closed_loop, nonlinear_cl,
  rl_compact, rl_transfer, compute).  In --partial mode missing cells are "--".

Inputs (code/, cost regime 5):
  training records   results_<b>/job_<lift>[_actor].json (last record; training_wall_s)
  regression floors  results_g1/g1_floor_<lift>[_p<p>].json, results_<b>/floor_<lift>[_p<p>].json
                     (last record; held-out error on the evaluation measure)
  open-loop scores   results_<b>/compare_<b>.json (dhgm_compare.py / dhgm_compare_m.py;
                     G1 included: closed-form reference)
  closed loop        results_<b>/rollout_<b>.json (schema rollout-v2: raw means over
                     the 50,000-episode common-random-number streams, paired
                     differences, gaps to V^ref on G2/G3, gap fractions on A2/B2/M2)
  RL and LTY         results_rl/compare_rl.json (compare-rl-v2; the closed-loop legs of
                     SAC, PPO and LTY, kept checkpoints, at every evaluation belief),
                     results_rl/curve_{sacb,rppo}_<B>_a<i>_s0.json,
                     results_lty/curve_lty_<B>_a<i>.json (dhgm_lty_curve.py)
  LTY baseline       results_lty/compare_lty.json (compare-lty-v1, dhgm_compare_lty.py:
                     the direct particle method of Lauriere-Tan-Yang, one policy per
                     training belief; its method and training records, for the kept
                     checkpoint, whose closed-loop leg must equal compare_rl.json's
                     bitwise)
  figure cache       results_g2/g2_slice_fields.npz (fig_g2_slice.py)

Every held-out accuracy number is measured on the evaluation measure
(dhgm_common.evaluation_scfg: the collocation measure with the component means
narrowed to U[-2, 2], every benchmark).  Open-loop scores and floor
records that record another measure (e.g. the
collocation measure, means U[-6, 6] on B and U[-3, 3] elsewhere, used before the
October 2026 evaluation-measure change) are refused as stale, so old and new
numbers never mix.  Since 2026-10-20 B trains on means U[-4, 4], A and M on
U[-3, 3] and G on U[-2, 2], the
evaluation range (dhgm_common.COLLOC_MEAN_HALFWIDTH, mirrored by
TRAIN_MEAN_HALFWIDTH below), with p = 40 features per 1-d map, except
p = 20 for the standardized moments (the Hermite order sweep: p = 8, 16, 24,
32).  The training records' range is checked against TRAIN_MEAN_HALFWIDTH
(stale_training_records, fatal); scores are checked against the evaluation
measure.

Prose checks.  Statements of the text that the numbers must support (e.g. "the
greedy DHGM policy outperforms SAC and PPO at all ten training conditions") are
evaluated as CLAIMS and printed at the end; a failing claim means the prose
needs an edit, not that the tables are wrong.  --strict-claims makes them fatal.

The module is import-safe: the figure scripts use its accessors (unc_acc,
ctl_acc, roll_leg, crl_leg, ...), which raise Missing for absent artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = Path(os.environ.get("DHGM_CODE_DIR", ROOT / "code")).resolve()
PAPER = Path(os.environ.get("DHGM_PAPER_DIR", ROOT / "paper_poc_revised")).resolve()

COST_REGIME = 5          # must equal dhgm_common.COST_REGIME
EVAL_MEAN_HALFWIDTH = 2.0  # must equal dhgm_common.EVAL_MEAN_HALFWIDTH
# training mean half-width per benchmark family; must equal
# dhgm_common.COLLOC_MEAN_HALFWIDTH (without the retired Q)
TRAIN_MEAN_HALFWIDTH = {"G": 2.0, "M": 3.0, "A": 3.0, "B": 4.0}
# training-seed exceptions (benchmark, lifting) -> seed of both policies; must
# equal campaign/rework_jobs.TRAIN_SEED (every other cell, and every
# regression fit, uses seed 0)
TRAIN_SEED = {("G2", "wquant"): 1}
N_EPISODES = 50_000      # closed-loop stream length (dhgm_rollout_lib.STREAM)


def set_dirs(code=None, paper=None):
    """Point the generators at another results tree / paper copy."""
    global CODE, PAPER
    if code:
        CODE = Path(code).resolve()
        os.environ["DHGM_CODE_DIR"] = str(CODE)
    if paper:
        PAPER = Path(paper).resolve()
        os.environ["DHGM_PAPER_DIR"] = str(PAPER)
    _JSON.clear()


# ---------------------------------------------------------------- names
FEATS = ["hermite", "mixture", "fourier", "cdf", "gaussmom", "wquant", "hell", "entropic"]
TENSOR = ["hermite2", "mixture2", "cdf2"]
TENSOR_OF = {"hermite": "hermite2", "mixture": "mixture2", "cdf": "cdf2"}
KEY = {"hermite": "hermite", "mixture": "rbf", "fourier": "fourier", "cdf": "cdf",
       "gaussmom": "moments", "wquant": "lmom", "hell": "sqrt", "entropic": "entropy",
       "hermite2": "hermite2", "mixture2": "rbf2", "cdf2": "cdf2"}
LABEL = {"hermite": "Hermite", "mixture": "Gaussian RBF", "fourier": "Fourier",
         "cdf": "smoothed CDF", "gaussmom": "standardized moments", "wquant": "L-moment",
         "hell": "square-root", "entropic": "local entropy",
         "hermite2": "Hermite (tensor)", "mixture2": "Gaussian RBF (tensor)",
         "cdf2": "smoothed CDF (tensor)"}
N_LINEAR = 5             # the first five maps are linear; a rule separates the rest
MODES = ("exact", "actor")
MODE_KEY = {"exact": "greedy", "actor": "actor"}

UNC = ("G1", "A1", "B1")                 # uncontrolled benchmarks with 1-d maps
HERMITE_P = (8, 16, 24, 32, 40)          # Hermite order sweep; p = 40 is the main cell
P_MAIN = HERMITE_P[-1]                   # features of every main 1-d cell but gaussmom (p = 20)
CTL_G = ("G2", "G3")
CTL_N = ("A2", "B2", "M2")
RL_BENCH = ("G2", "G3", "A2", "B2", "M2")
DHGM_LIFT = {"G2": "hermite", "G3": "hermite", "A2": "hermite", "B2": "hermite",
             "M2": "hermite2"}
# maps that close a similar share of the A2 gap (ssec:nonlinear-cl)
A2_CORE = ("hermite", "mixture", "fourier", "cdf", "wquant")
A2_LAG = ("gaussmom", "hell", "entropic")

# initial beliefs i = 1, 2 (variance convention N(mean, variance)) and the
# expected (m0, v0) of the JSON anchors (None: the balanced mixture)
BELIEF = {
    "G2": (r"$N(0,0.5)$", r"$N(1.5,0.25)$"),
    "G3": (r"$N(0,0.5)$", r"$N(1.5,0.25)$"),
    "A2": (r"$N(0,0.25)$", r"$\tfrac12N(\pm1,0.0625)$"),
    "B2": (r"$N(0,0.5)$", r"$N(1.5,0.25)$"),
    "M2": (r"$N(0,I_2)$", r"$\tfrac12N((0,\pm1),0.0625I_2)$"),
}
ANCHOR = {"G2": ((0.0, 0.5), (1.5, 0.25)), "G3": ((0.0, 0.5), (1.5, 0.25)),
          "B2": ((0.0, 0.5), (1.5, 0.25)), "A2": ((0.0, 0.25), None),
          "M2": (([0.0, 0.0], [1.0, 1.0]), None)}
# the full-width RL tables keep the short label; their captions define it
BELIEF_RL = {B: (b[0], "mixture" if B in ("A2", "M2") else b[1]) for B, b in BELIEF.items()}
# off-training evaluation beliefs of the transfer study (compare_rl conditions)
TRANSFER = {
    "G2": [("mirror", r"$N(-1.5,0.25)$")],
    "G3": [("mirror", r"$N(-1.5,0.25)$")],
    "A2": [("well", r"$N(-1,0.0625)$")],
    "B2": [("mirror", r"$N(-1.5,0.25)$")],
    "M2": [("branchplus", r"$N((0,1),0.0625I_2)$"),
           ("branchminus", r"$N((0,-1),0.0625I_2)$")],
}
# The RL settings of Table tab:appH-config (no tuning; the dhgm_rl_train.py
# defaults), checked against the args recorded in every production curve.
RL_CONFIG = {"sacb": dict(lr=1e-3, gamma_alg=1.0, target_entropy="auto", utd=0.125,
                          batch_size=4096, learning_starts=10_000, width=256, n_env=256,
                          herm_p=40, n_particles=1024),
             "rppo": dict(lr=3e-4, gamma_alg=1.0, ent_coef=0.0, n_epochs=10, batch_size=3200,
                          width=256, lstm=256, n_env=256)}
ALG_KEY = {"sacb": "sac", "rppo": "ppo"}
# The LTY settings stated in tab:appH-config (those of LTY's linear--quadratic example;
# no tuning), checked against the method record of compare_lty.json (descriptive
# strings, matched as substrings) and, through the parameter count, against the
# training record of every condition: DeepSets networks Phi1: R^{n+2} -> R^latent,
# Phi2: R^latent -> R^q, each with `hidden` hidden layers of the given width.
LTY_CONFIG = dict(particles_N=1024, width=32, latent=10, hidden=2, epochs=3000,
                  decisions_per_unit=100, euler_dt=1 / 500, decision_every=0.01, dtype="float64",
                  method_text=("no resampling", "->32->32->10", "10->32->32->q", "tanh", "clipped",
                               "discount 0.1", "Adam lr 1e-3", "batch M = 128", "K = 3000",
                               "512-episode selection stream", "30 snapshots", "pathwise", "L = N r"))
ALGS = ("sac", "ppo", "lty")             # the three baselines, in table order


# ---------------------------------------------------------------- reading
class Missing(Exception):
    """An artifact, or an entry of one, that the campaign has not produced
    yet (or that is stale): ``what`` names it, ``why`` says what is wrong."""

    def __init__(self, what, why="missing"):
        super().__init__(f"{what} ({why})")
        self.what, self.why = str(what), why


_JSON = {}


def load(rel):
    """JSON artifact under CODE (cached)."""
    if rel not in _JSON:
        p = CODE / rel
        if not p.exists():
            raise Missing(rel)
        _JSON[rel] = json.loads(p.read_text())
    return _JSON[rel]


def stamp(d, rel):
    """d if it carries the cost-regime stamp, else Missing (stale artifact)."""
    s = d.get("cost_regime") if isinstance(d, dict) else None
    if s != COST_REGIME:
        raise Missing(rel, f"stale: cost_regime {s!r} != {COST_REGIME}")
    return d


def eval_range_ok(mean_range, mass_range=None):
    """True for the evaluation measure: means U[-2, 2] (and, if given, unit
    mass); False for anything else, including absent or malformed values."""
    h = EVAL_MEAN_HALFWIDTH
    try:
        lo, hi = (float(x) for x in mean_range)
        ok = abs(lo + h) < 1e-12 and abs(hi - h) < 1e-12
        if mass_range is not None:
            ok = ok and all(abs(float(x) - 1.0) < 1e-12 for x in mass_range)
    except (TypeError, ValueError):
        return False
    return ok


def eval_measured(d, rel, key="eval_measure"):
    """d if its scoring measure d[key] (a SamplerConfig record) is the
    evaluation measure, else Missing (scored on another measure: stale)."""
    m = d.get(key) if isinstance(d, dict) else None
    if not isinstance(m, dict):
        raise Missing(rel, "stale: no evaluation-measure record; rescore")
    if not eval_range_ok([m.get("mean_lo"), m.get("mean_hi")],
                         [m.get("mass_lo"), m.get("mass_hi")]):
        raise Missing(rel, f"stale: scored on means U[{m.get('mean_lo')}, {m.get('mean_hi')}], "
                           f"not the evaluation measure U[-{EVAL_MEAN_HALFWIDTH:g}, "
                           f"{EVAL_MEAN_HALFWIDTH:g}]; rescore")
    return d


# every training record: main and p-sweep cells, floors
TRAIN_RECORDS = ("results_*/job_*.json", "results_g1/g1_*.json",
                 "results_*/floor_*.json")


def stale_training_records():
    """The training records (the last record of each file) whose training
    measure is not their benchmark's collocation measure, means
    U[-h, h] with h = TRAIN_MEAN_HALFWIDTH of the family: a network
    trained on another measure must never be scored with the current
    ones, nor one trained with a seed other than TRAIN_SEED's.  Returns
    "path: reason" strings."""
    bad = []
    for pat in TRAIN_RECORDS:
        for f in sorted(CODE.glob(pat)):
            d = json.loads(f.read_text())
            r = d[-1] if isinstance(d, list) else d
            rel = str(f.relative_to(CODE))
            try:
                h = TRAIN_MEAN_HALFWIDTH[r["benchmark"][0]]
                lo, hi = (float(x) for x in r["mean_range"])
            except (KeyError, TypeError, ValueError, IndexError):
                bad.append(f"{rel}: no benchmark/mean_range record")
                continue
            if abs(lo + h) > 1e-12 or abs(hi - h) > 1e-12:
                bad.append(f"{rel}: trained on means U[{lo:g}, {hi:g}], "
                           f"not U[-{h:g}, {h:g}]")
            floor = r["benchmark"].endswith("-floor")
            want = 0 if floor else TRAIN_SEED.get((r["benchmark"], r.get("lifting")), 0)
            if r.get("seed") != want:
                bad.append(f"{rel}: seed {r.get('seed')}, not {want}")
            # input scaling (dhgm_common.input_standardization): pooled for
            # the L-moments, coordinatewise for the standardized moments,
            # none otherwise (November 2026); records from before the field
            # existed were coordinatewise, wquant pooled
            lift = r.get("lifting")
            want_std = {"wquant": "pooled", "gaussmom": "coordinatewise"}.get(lift, "none")
            got_std = r.get("input_standardization",
                            "pooled" if lift == "wquant" else "coordinatewise")
            if got_std != want_std:
                bad.append(f"{rel}: input standardization {got_std}, not {want_std}")
    return bad


def entry(d, rel, *path):
    """d[path[0]][path[1]]... or Missing naming the entry."""
    for k in path:
        try:
            d = d[k]
        except (KeyError, IndexError, TypeError):
            raise Missing(f"{rel} [{'/'.join(map(str, path))}]") from None
        if d is None:
            raise Missing(f"{rel} [{'/'.join(map(str, path))}]", "null")
    return d


def rec(rel):
    """Last record of a training/floor JSON (a list of records), regime 5."""
    d = load(rel)
    r = d[-1] if isinstance(d, list) else d
    return stamp(r, rel)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- paths (mirror dhgm_run.cell_paths / dhgm_supervised.out_path)
def _tag(lift, p=None):
    return lift if p in (None, P_MAIN) or lift in TENSOR else f"{lift}_p{p}"


def cell_json(B, lift, p=None, actor=False):
    if B == "G1":
        return f"results_g1/g1_{_tag(lift, p)}.json"
    return f"results_{B.lower()}/job_{_tag(lift, p)}{'_actor' if actor else ''}.json"


def floor_json(B, lift, p=None, cold=False):
    """The warm regression fit's record, or the cold fit's (cold=True)."""
    t = ("cold_" if cold else "") + _tag(lift, p)
    if B == "G1":
        return f"results_g1/g1_floor_{t}.json"
    return f"results_{B.lower()}/floor_{t}.json"


def compare_json(B):
    """Open-loop scores of B on the evaluation measure (regime 5)."""
    rel = f"results_{B.lower()}/compare_{B.lower()}.json"
    return rel, eval_measured(stamp(load(rel), rel), rel)


# ---------------------------------------------------------------- accessors
def unc_acc(B, lift, p=None):
    """Residual-trained accuracy of an uncontrolled cell on the held-out
    evaluation stream (fractions): err/q95 = mean/95th-percentile relative
    value error, res = RMS residual.  G1 against the closed form, A1/B1/M1
    against the kernel references (compare_<b>.json)."""
    rel, c = compare_json(B)
    if p in (None, P_MAIN):
        row = entry(c, rel, "liftings", lift)
    else:
        row = entry(c, rel, "psweep", lift, str(p))
    return {"err": row["ref_mean_rel_err"], "q95": row["ref_q95_rel_err"],
            "res": row["residual_rms_common"]}


def unc_reg(B, lift, p=None):
    """Regression (supervised floor) error on the held-out evaluation
    stream: the smaller of the cold fit (random initialization) and the
    warm fit (from the residual-trained network); both must exist.
    init = which of the two it is."""
    errs = {}
    for cold in (True, False):
        rel = floor_json(B, lift, p, cold)
        fl = rec(rel)
        if not eval_range_ok(fl.get("eval_mean_range"), fl.get("eval_mass_range")):
            raise Missing(rel, f"stale: held-out stream on means {fl.get('eval_mean_range')}, not "
                               f"the evaluation measure; rerun the floor")
        if ("floor_init" in fl) == cold:
            raise Missing(rel, f"stale: a {'warm' if cold else 'cold'} fit in the "
                               f"{'cold' if cold else 'warm'} slot; rerun it")
        errs["cold" if cold else "warm"] = fl["floor_mean_rel_err"]
    init = min(errs, key=errs.get)
    return {"reg": errs[init], "init": init, **errs}


def ctl_acc(B, mode, lift):
    """G2/G3: value and control errors on single-Gaussian beliefs, residual
    on the mixture stream."""
    rel, c = compare_json(B)
    r = entry(c, rel, "modes", mode, lift)
    return {"err": r["fd_mean_rel_err"], "q95": r["fd_q95_rel_err"],
            "ctrl": r["u_ref_mean_rel_err"], "ctrlq95": r["u_ref_q95_rel_err"],
            "res": r["residual_rms_common"]}


def ctl_reg(B, lift):
    return unc_reg(B, lift)["reg"]


def roll_rel(B):
    return f"results_{B.lower()}/rollout_{B.lower()}.json"


def roll(B):
    rel = roll_rel(B)
    d = stamp(load(rel), rel)
    if d.get("schema") != "rollout-v2":
        raise Missing(rel, f"schema {d.get('schema')!r} != 'rollout-v2'")
    return d


def roll_anchor(B, a):
    """Block of training belief a (0 or 1) of rollout_<b>.json."""
    rel = roll_rel(B)
    for blk in roll(B)["anchors"]:
        if blk["index"] == a:
            return blk
    raise Missing(f"{rel} [anchor {a}]")


def roll_leg(B, a, leg):
    """A leg of the rollout JSON: "u0", "fi", "ref" (G2/G3) or "<mode>/<lift>"."""
    blk = roll_anchor(B, a)
    if leg in ("u0", "fi"):
        row = blk.get(leg)
    elif leg == "ref":
        row = blk.get("ref_leg")
    else:
        mode, lift = leg.split("/")
        row = blk.get("configs", {}).get(mode, {}).get(lift)
    if row is None or "J" not in row:
        raise Missing(f"{roll_rel(B)} [a{a} {leg}]")
    return row


def roll_ref(B, a, key):
    """Reference value of a belief: V_ref, W_A (G2/G3) or V_kernel (A2/B2/M2)."""
    return entry(roll_anchor(B, a), roll_rel(B), "refs", key)


def g_gap(B, a, leg):
    """(gap, se) of a G2/G3 leg in % of V^ref: 100 (J - V_ref)/|V_ref|, raw mean."""
    row, V = roll_leg(B, a, leg), roll_ref(B, a, "V_ref")
    return 100 * (row["J"] - V) / abs(V), 100 * row["se"] / abs(V)


def n_impr(B, a, leg):
    """Paired improvement over no control, (mean, se) = J0 - J."""
    row = roll_leg(B, a, leg)
    d = entry(row, f"{roll_rel(B)} a{a} {leg}", "impr_vs_u0")
    return d["mean"], d["se"]


def n_frac(B, a, leg):
    """Fraction of the no-control to full-information gap closed (mean, se)."""
    d = entry(roll_leg(B, a, leg), f"{roll_rel(B)} a{a} {leg}", "frac_closed")
    return d["mean"], d["se"]


def dhgm_rows(B, a):
    """(mode, lift) of every DHGM leg at belief a, in table order."""
    names = TENSOR if B == "M2" else FEATS
    return [(m, n) for n in names for m in MODES]


def crl():
    rel = "results_rl/compare_rl.json"
    d = stamp(load(rel), rel)
    if d.get("schema") != "compare-rl-v2":
        raise Missing(rel, f"schema {d.get('schema')!r} != 'compare-rl-v2'")
    return d


def conds(B):
    """(condition, label) of every evaluation belief, training beliefs first."""
    return [("a0", BELIEF_RL[B][0]), ("a1", BELIEF_RL[B][1])] + TRANSFER[B]


def rl_leg_name(B, pol, cond=None):
    """compare_rl leg of a policy key: greedy, actor, zero, fullinfo,
    sac1/sac2/ppo1/ppo2/lty1/lty2 (trained at belief 1/2), sac/ppo/lty
    (trained at the training condition ``cond``), sacfinal/ppofinal/ltyfinal
    (final iterates there)."""
    lift = DHGM_LIFT[B]
    fixed = {"greedy": f"exact/{lift}", "actor": f"actor/{lift}", "zero": "u0", "fullinfo": "fi"}
    if pol in fixed:
        return fixed[pol]
    alg = {"sac": "sacb", "ppo": "rppo", "lty": "lty"}[pol[:3]]
    rest = pol[3:]
    if rest in ("1", "2"):
        return f"{alg}_a{int(rest) - 1}"
    i = int(cond[1])
    return f"{alg}_a{i}" + ("_final" if rest == "final" else "")


def crl_leg(B, cond, leg):
    rel = "results_rl/compare_rl.json"
    c = entry(crl(), rel, "benchmarks", B, "conditions", cond)
    row = c.get("legs", {}).get(leg)
    if row is None:
        raise Missing(f"{rel} [{B} {cond} {leg}]")
    return row


def crl_pol(B, cond, pol):
    return crl_leg(B, cond, rl_leg_name(B, pol, cond))


LTY_REL = "results_lty/compare_lty.json"


def clty():
    """compare_lty.json: LTY's direct particle method at the ten training
    conditions (its method and training records; the closed-loop legs at
    every belief are in compare_rl.json)."""
    d = stamp(load(LTY_REL), LTY_REL)
    if d.get("schema") != "compare-lty-v1":
        raise Missing(LTY_REL, f"schema {d.get('schema')!r} != 'compare-lty-v1'")
    return d


def lty_cond(B, cond):
    """Block of training condition cond ("a0", "a1") of compare_lty.json."""
    return entry(clty(), LTY_REL, "benchmarks", B, "conditions", cond)


def lty_get(B, cond, *path):
    """An entry of a condition block: ("legs", "lty", ...) is the closed-loop
    leg (fields as an RL leg of compare_rl.json), "greedy" the DHGM leg it is
    paired with, "train" the training record, "crn_identity"."""
    return entry(lty_cond(B, cond), f"{LTY_REL} [{B} {cond}]", *path)


def lty_leg(B, cond):
    return lty_get(B, cond, "legs", "lty")


def lty_minutes(B, a):
    """Wall-clock minutes of the LTY training run at belief a (compilation
    and graph capture included, the monitoring validations excluded, as
    checkpoint evaluation is excluded from the RL times)."""
    return lty_get(B, f"a{a}", "train", "train_s") / 60


def lty_curve(B, a):
    """results_lty/curve_lty_<B>_a<a>.json: the 30 selection-stream
    evaluations of the run's snapshots and its kept checkpoint."""
    rel = f"results_lty/curve_lty_{B}_a{a}.json"
    d = load(rel)
    if d.get("schema") != "lty-curve-v1" or d.get("completed") is not True:
        raise Missing(rel, "not a completed lty-curve-v1 record")
    return d


def lty_rel_margin(B, cond):
    """Paired excess of LTY over greedy DHGM, relative to the greedy cost."""
    return crl_pol(B, cond, "lty")["dJ_vs_greedy"]["mean"] / crl_pol(B, cond, "greedy")["J"]


def curve(tag, complete=True):
    rel = f"results_rl/curve_{tag}.json"
    d = load(rel)
    if complete and d.get("completed") is not True:
        raise Missing(rel, "run not completed")
    return d


def rl_minutes(alg, B, a):
    """Training minutes of one RL run, checkpoint evaluation excluded
    (wall_s - eval_s of the final record; both cumulative), and its
    transition count."""
    d = curve(f"{alg}_{B}_a{a}_s0")
    r = d["records"][-1]
    return (r["wall_s"] - r["eval_s"]) / 60, d["num_timesteps"]


def dhgm_minutes(B, mode):
    """Training minutes of the Hermite network (tensor Hermite on M2)."""
    rel = cell_json(B, DHGM_LIFT[B], actor=(mode == "actor"))
    r = rec(rel)
    want = "actor-dsgnar" if mode == "actor" else "exact"
    if r.get("inner") != want:
        raise Missing(rel, f"inner {r.get('inner')!r} != {want!r}")
    return r["training_wall_s"] / 60


G2_SLICE = "results_g2/g2_slice_fields.npz"
_NPZ = {}


def g2_slice():
    """fig_g2_slice.py's fields; stale if the checkpoint changed."""
    if G2_SLICE not in _NPZ:
        p = CODE / G2_SLICE
        if not p.exists():
            raise Missing(G2_SLICE)
        with np.load(p) as z:
            _NPZ[G2_SLICE] = {k: z[k] for k in z.files}
    F = _NPZ[G2_SLICE]
    ck = CODE / "results_g2/ckpt_hermite.pt"
    if "ckpt_sha256" not in F:
        raise Missing(G2_SLICE, "stale: no checkpoint hash; rerun fig_g2_slice.py")
    if ck.exists() and sha256(ck) != str(F["ckpt_sha256"]):
        raise Missing(G2_SLICE, "stale: results_g2/ckpt_hermite.pt changed; rerun fig_g2_slice.py")
    if "mean_range" not in F or "eval_mean_range" not in F:
        raise Missing(G2_SLICE, "stale: no mean_range/eval_mean_range; rerun fig_g2_slice.py")
    if not eval_range_ok([float(x) for x in F["eval_mean_range"]]):
        raise Missing(G2_SLICE, "stale: eval_mean_range is not the evaluation measure; "
                                "rerun fig_g2_slice.py")
    return F


# ---------------------------------------------------------------- formatting
def sig(x, n=3):
    """Fixed-point string with n significant figures (never exponent notation)."""
    if x == 0 or not math.isfinite(x):
        return "0" if x == 0 else str(x)
    e = math.floor(math.log10(abs(x)))
    dec = max(0, n - 1 - e)
    s = f"{x:.{dec}f}"
    # rounding can carry into a new decade (e.g. 9.996 -> 10.00)
    e2 = math.floor(math.log10(abs(float(s)))) if float(s) != 0 else e
    if e2 > e:
        s = f"{x:.{max(0, n - 1 - e2)}f}"
    return s


def pct_text(frac, n=3):
    """A fraction as a percentage for running text: '0.0116\\%'."""
    return sig(100 * frac, n) + r"\%"


def pct_cell(frac, n=3):
    """A fraction as a percentage for a table cell (unit in the header)."""
    return sig(100 * frac, n)


def signed(x, dec):
    s = f"{x:+.{dec}f}"
    if float(s) == 0:
        s = f"{0:.{dec}f}"
    return s


def pm_dec(se, cap=4):
    """Decimals that show the standard error to two significant figures."""
    if se <= 0 or not math.isfinite(se):
        return cap
    return int(min(cap, max(0, 1 - math.floor(math.log10(se)))))


def pm_text(mean, se, cap=4, sci_below=None):
    """'$+5.51\\pm0.16$': the standard error to two significant figures.
    Differences resolved below 1e-4 (or ``sci_below``) are written with a
    common power of ten."""
    if 0 < se < (sci_below if sci_below is not None else 5 * 10 ** -(cap + 1)):
        k = math.floor(math.log10(se))
        return f"$({signed(mean / 10 ** k, 1)}\\pm{se / 10 ** k:.1f})\\times10^{{{k}}}$"
    d = pm_dec(se, cap)
    return f"${signed(mean, d)}\\pm{se:.{d}f}$"


def gap_text(g):
    """A gap in % for running text: '$+0.12\\%$'."""
    return f"${signed(g, 2)}\\%$"


def gap_cell(g):
    return f"${signed(g, 2)}$"


def se_text(se):
    """A standard error in % for running text: '0.031\\%'."""
    return sig(se, 2) + r"\%"


def minutes(m):
    return f"{m:.1f}"


def plain(x, dec):
    """Unsigned decimal; negative values go to math mode for a proper minus."""
    s = f"{x:.{dec}f}"
    return f"${s}$" if s.startswith("-") else s


def bold(cell):
    return r"\textbf{" + cell + "}"


def count_text(n):
    """An integer with LaTeX thousands separators: 50{,}000."""
    return f"{n:,}".replace(",", "{,}")


def rl_dj_text(pol, d):
    """Paired cost difference: SAC/PPO at three decimals; the DHGM actor and
    LTY (whose s.e. go down to 3e-4) with the s.e. to two significant figures
    (at most four decimals), with a common power of ten when the s.e. is
    below 1e-4."""
    if pol in ("sac", "ppo"):
        return f"${signed(d['mean'], 3)}\\pm{d['se']:.3f}$"
    return pm_text(d["mean"], d["se"], cap=4, sci_below=1e-4)


def unsigned_zero(s):
    r"""Print a value that rounds to zero without a sign: $-0.000\pm0.015$ -> $0.000\pm0.015$."""
    return re.sub(r"(?<![0-9.])-(0\.0+)(?![0-9])", r"\1", s)


# ---------------------------------------------------------------- registry
class Registry:
    """name -> (thunk returning the formatted value, source description)."""

    def __init__(self):
        self.items = {}

    def add(self, name, fn, src):
        assert name not in self.items, name
        self.items[name] = (fn, src)


def mk_range(vals, dec=3, sign=False):
    lo, hi = min(vals), max(vals)
    f = (lambda v: f"{v:+.{dec}f}") if sign else (lambda v: f"{v:.{dec}f}")
    return f"${f(lo)}$--${f(hi)}$"


def frac_vals(B, a, rows=None):
    return {(m, n): n_frac(B, a, f"{m}/{n}")[0] for m, n in (rows or dhgm_rows(B, a))}


def register_keys(R):
    """Every \\res key the generators know how to produce (evaluated lazily:
    only the keys the paper uses are computed)."""
    # ---- uncontrolled accuracy: G1, A1, B1 (1-d maps), M1 (tensor maps)
    for B in UNC + ("M1",):
        src_acc = f"results_{B.lower()}/compare_{B.lower()}.json"
        for n in (TENSOR if B == "M1" else FEATS):
            R.add(f"{B}.err.{KEY[n]}", lambda B=B, n=n: pct_text(unc_acc(B, n)["err"]), src_acc)

    # ---- G2, G3: open-loop accuracy of the greedy critics (value and control errors)
    for B in CTL_G:
        src = f"results_{B.lower()}/compare_{B.lower()}.json"
        for n in FEATS:
            for q in ("err", "ctrl"):
                R.add(f"{B}.greedy.{q}.{KEY[n]}", lambda B=B, n=n, q=q: pct_text(ctl_acc(B, "exact", n)[q]),
                      src)

    # ---- G2, G3: closed loop (gaps to V^ref)
    for B in CTL_G:
        src = roll_rel(B)
        for i, a in ((1, 0), (2, 1)):
            for n in FEATS:
                R.add(f"{B}.greedy.gap{i}.{KEY[n]}",
                      lambda B=B, a=a, n=n: gap_text(g_gap(B, a, f"exact/{n}")[0]), src)

    def g_all_se():
        """Standard errors (% of V^ref) of every entry of tab:g-closed-loop."""
        out = []
        for B in CTL_G:
            for a in (0, 1):
                legs = [f"{m}/{n}" for m in MODES for n in FEATS] + ["ref", "u0", "fi"]
                out += [g_gap(B, a, leg)[1] for leg in legs]
        return out
    R.add("G.gapse.min", lambda: se_text(min(g_all_se())), "results_g{2,3}/rollout_g{2,3}.json")
    R.add("G.gapse.max", lambda: se_text(max(g_all_se())), "results_g{2,3}/rollout_g{2,3}.json")

    # ---- A2, B2, M2: closed loop (fractions of the gap closed)
    for B in CTL_N:
        src = roll_rel(B)
        names = TENSOR if B == "M2" else FEATS
        for i, a in ((1, 0), (2, 1)):
            for n in names:
                # the greedy fraction as a percentage, for running text beside other percentages
                R.add(f"{B}.greedy.fracpct{i}.{KEY[n]}",
                      lambda B=B, a=a, n=n: pct_text(n_frac(B, a, f"exact/{n}")[0], 2), src)
            # range of the gap fractions over all DHGM policies at the belief
            R.add(f"{B}.frac{i}.min", lambda B=B, a=a: f"${min(frac_vals(B, a).values()):.2f}$", src)
            R.add(f"{B}.frac{i}.max", lambda B=B, a=a: f"${max(frac_vals(B, a).values()):.2f}$", src)
            if B == "A2":
                core = (lambda a=a: [n_frac("A2", a, f"{m}/{n}")[0] for m in MODES for n in A2_CORE])
                R.add(f"A2.fraccore{i}.lo", lambda core=core: f"${min(core()):.2f}$", src)
                R.add(f"A2.fraccore{i}.hi", lambda core=core: f"${max(core()):.2f}$", src)

    # ---- stream length and filter calibration
    def n_paired():
        ns = {roll(B)["config"]["n_roll"] for B in CTL_G + CTL_N}
        if len(ns) != 1:
            raise ValueError(f"rollout streams of different lengths: {ns}")
        return count_text(ns.pop())
    R.add("n.paired", n_paired, "results_<b>/rollout_<b>.json [config/n_roll]")

    def tracks(B):
        if B == "ref":
            return [roll_leg(G, a, "ref")["track_ratio"] for G in CTL_G for a in (0, 1)]
        return [roll_leg(B, a, f"{m}/{n}")["track_ratio"] for a in (0, 1) for m, n in dhgm_rows(B, a)]
    for B in CTL_G + CTL_N + ("ref",):
        R.add(f"track.{B}", lambda B=B: mk_range(tracks(B), 3),
              "results_g{2,3}/rollout_g{2,3}.json [ref_leg]" if B == "ref" else roll_rel(B))

    # ---- RL comparison (compare_rl.json; one seed)
    crl_src = "results_rl/compare_rl.json"
    for B in RL_BENCH:
        for i, cond in ((1, "a0"), (2, "a1")):
            for pol in ALGS:
                # paired excess over greedy DHGM, relative to its cost
                R.add(f"RL.{B}.{i}.dJrel.{pol}", lambda B=B, c=cond, p=pol: pct_text(
                    entry(crl_pol(B, c, p), crl_src, "dJ_vs_greedy", "mean") / crl_pol(B, c, "greedy")["J"], 2),
                    crl_src)
        for v, (cond, _) in enumerate(conds(B), start=1):
            for pol in ("greedy", "actor", "sac1", "sac2", "ppo1", "ppo2", "lty1", "lty2"):
                # three decimals, as in the cells of fig:transfer (fig_rl_transfer.py)
                R.add(f"RLx.{B}.{v}.norm.{pol}", lambda B=B, c=cond, p=pol: plain(
                    entry(crl_pol(B, c, p), crl_src, "norm_cost", "mean"), 3), crl_src)

    def rl_z():
        """Paired z = dJ/se of SAC, PPO and LTY against greedy DHGM at the ten
        training conditions."""
        out = {}
        for B in RL_BENCH:
            for c in ("a0", "a1"):
                for k in ALGS:
                    d = entry(crl_pol(B, c, k), crl_src, "dJ_vs_greedy")
                    out[(B, c, k)] = d["mean"] / d["se"]
        return out
    R.add("RL.zmin", lambda: f"{math.floor(min(rl_z().values()))}", crl_src)

    def away():
        """Every RL policy away from its training belief: worse than no
        control by > 2 paired s.e."""
        out = []
        for B in RL_BENCH:
            for cond, _ in conds(B):
                for pol in ("sac1", "sac2", "ppo1", "ppo2", "lty1", "lty2"):
                    if cond == f"a{int(pol[-1]) - 1}":
                        continue
                    u = entry(crl_pol(B, cond, pol), crl_src, "dJ_vs_u0")
                    out.append(u["mean"] > 2 * u["se"])
        return out
    R.add("RLx.away.n", lambda: f"{len(away())}", crl_src)
    R.add("RLx.away.worse", lambda: f"{sum(away())}", crl_src)

    # ---- training minutes per run (ranges over the benchmarks and beliefs)
    for mode in MODES:
        R.add(f"compute.range.{MODE_KEY[mode]}", lambda m=mode: mk_range(
            [dhgm_minutes(B, m) for B in RL_BENCH], 1).replace("$", ""), "results_<b>/job_hermite[_actor].json")
    for alg, k in ALG_KEY.items():
        R.add(f"compute.range.{k}", lambda alg=alg: mk_range(
            [rl_minutes(alg, B, a)[0] for B in RL_BENCH for a in (0, 1)], 1).replace("$", ""),
            f"results_rl/curve_{alg}_<B>_a<i>_s0.json")
    R.add("compute.range.lty", lambda: mk_range(
        [lty_minutes(B, a) for B in RL_BENCH for a in (0, 1)], 1).replace("$", ""), LTY_REL + " [train]")


def register_macros(M):
    r"""The \BENCH macros the prose uses (emitted as \newcommand)."""
    def wins():
        """Training conditions at which greedy DHGM costs less than all three
        baselines (SAC, PPO, LTY; same stream), and their number."""
        n = w = 0
        for B in RL_BENCH:
            for cond in ("a0", "a1"):
                g = crl_pol(B, cond, "greedy")["J"]
                n += 1
                w += all(g < crl_pol(B, cond, k)["J"] for k in ALGS)
        return w, n
    M.add("BENCHRLDHGMwins", lambda: f"{wins()[0]}", "results_rl/compare_rl.json")
    return wins


# ---------------------------------------------------------------- tables
HEADER = "% Generated by code/paper/make_tables.py from the saved results -- do not edit."
DASH = "--"


class Ctx:
    """Collects the artifacts a table waits for; val() returns None for them."""

    def __init__(self):
        self.missing = {}

    def val(self, fn):
        try:
            return fn()
        except Missing as e:
            self.missing.setdefault(e.what, e.why)
            return None


class FigData(Ctx):
    """Ctx for the figure scripts: ``finish`` lists what is missing and, unless
    ``partial``, stops before plotting."""

    def __init__(self, name, partial=False):
        super().__init__()
        self.name, self.partial = name, partial

    def finish(self):
        if not self.missing:
            return
        print(f"[{self.name}] missing artifacts/entries:")
        for what, why in sorted(self.missing.items()):
            print(f"  {what} ({why})")
        if not self.partial:
            raise SystemExit(f"[{self.name}] {len(self.missing)} inputs missing "
                             "(--partial plots what exists)")


def fig_argparser(doc):
    ap = argparse.ArgumentParser(description=(doc or "").strip().split("\n")[0])
    ap.add_argument("--partial", action="store_true", help="plot what exists, leave the rest blank")
    return ap


def fmt(v, f):
    return DASH if v is None else f(v)


def best_of(vals):
    """Key of the smallest available value (None if none)."""
    avail = {k: v for k, v in vals.items() if v is not None}
    return min(avail, key=avail.get) if avail else None


def acc_uncontrolled_table(ctx):
    r"""G1, A1, B1 and M1 in one float.  Block 1: RMS residual, mean and 95th
    percentile relative value error (%) on G1, A1, B1, then the Hermite map
    with p = 8, 16, 24, 32, 40 features.  Block 2: regression errors (%) of the same
    rows and the tensor dictionaries on M1.  Bold: best of the eight maps per
    column."""
    qs = ("res", "err", "q95")
    acc = {(B, n): ctx.val(lambda B=B, n=n: unc_acc(B, n)) for B in UNC for n in FEATS}
    reg = {(B, n): ctx.val(lambda B=B, n=n: unc_reg(B, n)) for B in UNC for n in FEATS}
    hacc = {(B, p): ctx.val(lambda B=B, p=p: unc_acc(B, "hermite", p)) for B in UNC for p in HERMITE_P}
    hreg = {(B, p): ctx.val(lambda B=B, p=p: unc_reg(B, "hermite", p)) for B in UNC for p in HERMITE_P}
    macc = {n: ctx.val(lambda n=n: unc_acc("M1", n)) for n in TENSOR}
    mreg = {n: ctx.val(lambda n=n: unc_reg("M1", n)) for n in TENSOR}

    def q_of(d, q):
        return None if d is None else d[q]

    best = {(B, q): best_of({n: q_of(acc[(B, n)], q) for n in FEATS}) for B in UNC for q in qs}
    best.update({(B, "reg"): best_of({n: q_of(reg[(B, n)], "reg") for n in FEATS}) for B in UNC})
    mbest = {q: best_of({n: q_of(macc[n], q) for n in TENSOR}) for q in qs}
    mbest["reg"] = best_of({n: q_of(mreg[n], "reg") for n in TENSOR})

    def num(v, q):
        return DASH if v is None else (sig(v) if q == "res" else pct_cell(v))

    def regcell(r, is_best):
        if r is None:
            return DASH
        c = pct_cell(r["reg"])
        return bold(c) if is_best else c

    lines = [HEADER, r"\begingroup\footnotesize\setlength{\tabcolsep}{1.8pt}%",
             r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{B}}}" for B in UNC) + r"\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
             r"Feature map" + r" & RMS res. & mean & 95th" * 3 + r"\\", r"\midrule"]
    for k, n in enumerate(FEATS):
        if k == N_LINEAR:
            lines.append(r"\midrule")
        cells = []
        for B in UNC:
            for q in qs:
                c = num(q_of(acc[(B, n)], q), q)
                cells.append(bold(c) if best[(B, q)] == n else c)
        lines.append(f"{LABEL[n]} & " + " & ".join(cells) + r"\\")
    lines += [r"\midrule", r"\multicolumn{10}{@{}l}{Hermite map with $p$ features}\\"]
    for p in HERMITE_P:
        cells = [num(q_of(hacc[(B, p)], q), q) for B in UNC for q in qs]
        lines.append(f"\\quad $p={p}$ & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\medskip",
              r"\setlength{\tabcolsep}{6pt}%",
              r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
              r" & \multicolumn{4}{c}{regression error (\%)} & \multicolumn{3}{c}{M1, tensor dictionary}\\",
              r"\cmidrule(lr){2-5}\cmidrule(l){6-8}",
              r"Feature map & " + " & ".join(UNC) + r" & M1 & RMS res. & mean & 95th\\", r"\midrule"]
    for k, n in enumerate(FEATS):
        if k == N_LINEAR:
            lines.append(r"\midrule")
        cells = [regcell(reg[(B, n)], best[(B, "reg")] == n) for B in UNC]
        t = TENSOR_OF.get(n)
        if t:
            cells.append(regcell(mreg[t], mbest["reg"] == t))
            for q in qs:
                c = num(q_of(macc[t], q), q)
                cells.append(bold(c) if mbest[q] == t else c)
        else:
            cells += [""] * 4
        lines.append(f"{LABEL[n]} & " + " & ".join(cells) + r"\\")
    lines += [r"\midrule", r"\multicolumn{8}{@{}l}{Hermite map with $p$ features}\\"]
    for p in HERMITE_P:
        cells = [regcell(hreg[(B, p)], False) for B in UNC] + [""] * 4
        lines.append(f"\\quad $p={p}$ & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"\endgroup"]
    return "\n".join(lines) + "\n"


def acc_controlled_table(ctx, B):
    qs = ("res", "err", "q95", "ctrl", "ctrlq95")
    acc = {(m, n): ctx.val(lambda m=m, n=n: ctl_acc(B, m, n)) for m in MODES for n in FEATS}
    reg = {n: ctx.val(lambda n=n: ctl_reg(B, n)) for n in FEATS}
    best = {(m, q): best_of({n: None if acc[(m, n)] is None else acc[(m, n)][q] for n in FEATS})
            for m in MODES for q in qs}
    best_reg = best_of(reg)
    lines = [HEADER,
             r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{value error (\%)} & \multicolumn{2}{c}{control error (\%)}\\",
             r"\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"Feature map & policy & regression (\%) & RMS residual & mean & 95th pct. & mean & 95th pct.\\",
             r"\midrule"]
    for k, n in enumerate(FEATS):
        if k == N_LINEAR:
            lines.append(r"\midrule")
        for m in MODES:
            cells = [""]
            if m == "exact":
                c = fmt(reg[n], pct_cell)
                cells = [bold(c) if n == best_reg else c]
            for q in qs:
                v = None if acc[(m, n)] is None else acc[(m, n)][q]
                c = DASH if v is None else (sig(v) if q == "res" else pct_cell(v))
                cells.append(bold(c) if best[(m, q)] == n else c)
            name = LABEL[n] if m == "exact" else ""
            lines.append(f"{name} & {MODE_KEY[m]} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def g_closed_loop_table(ctx):
    """Gaps (J - V_ref)/|V_ref| in % at both initial beliefs, G2 and G3,
    greedy and actor policies; the reference feedback, no control and full
    information below (one value per benchmark and belief)."""
    order = [(a, B, mode) for a in (0, 1) for B in CTL_G for mode in MODES]
    lines = [HEADER,
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{8}{c}{Gap to the reference value (\% of $V^{\mathrm{ref}}$)}\\",
             r"\cmidrule(l){2-9}",
             r" & \multicolumn{4}{c}{Initial belief $N(0,0.5)$} & \multicolumn{4}{c}{Initial belief $N(1.5,0.25)$}\\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
             r" & \multicolumn{2}{c}{G2} & \multicolumn{2}{c}{G3} & \multicolumn{2}{c}{G2} & \multicolumn{2}{c}{G3}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r"Feature map & greedy & actor & greedy & actor & greedy & actor & greedy & actor\\",
             r"\midrule"]

    def gap(B, a, leg):
        g = ctx.val(lambda: g_gap(B, a, leg))
        return DASH if g is None else gap_cell(g[0])

    for k, n in enumerate(FEATS):
        if k == N_LINEAR:
            lines.append(r"\midrule")
        lines.append(f"{LABEL[n]} & " + " & ".join(gap(B, a, f"{m}/{n}") for a, B, m in order) + r"\\")
    lines.append(r"\midrule")
    for leg, lab in (("ref", "reference feedback"), ("u0", "no control"), ("fi", "full information")):
        lines.append(f"{lab} & " + " & ".join(r"\multicolumn{2}{c}{" + gap(B, a, leg) + "}"
                                              for a in (0, 1) for B in CTL_G) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def nonlinear_cl_table(ctx):
    """Paired improvements J0 - J (+- paired s.e.) on A2, B2, M2: one row
    block per benchmark (its two initial beliefs as columns), each closed by
    the full-information feedback."""
    lines = [HEADER,
             r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
             r"Feature map & policy & initial belief 1 & initial belief 2\\"]
    for B in CTL_N:
        names = TENSOR if B == "M2" else FEATS
        lines += [r"\midrule",
                  rf"\multicolumn{{2}}{{@{{}}l}}{{\textit{{{B}}}}} & {BELIEF[B][0]} & {BELIEF[B][1]}\\",
                  r"\addlinespace[1pt]"]

        for k, n in enumerate(names):
            if names is FEATS and k == N_LINEAR:
                lines.append(r"\addlinespace[2pt]")
            for m in MODES:
                cells = []
                for a in (0, 1):
                    v = ctx.val(lambda a=a, m=m, n=n: n_impr(B, a, f"{m}/{n}"))
                    cells.append(DASH if v is None else pm_text(*v))
                name = LABEL[n] if m == "exact" else ""
                lines.append(f"{name} & {MODE_KEY[m]} & " + " & ".join(cells) + r"\\")
        lines.append(r"\addlinespace[2pt]")
        cells = []
        for a in (0, 1):
            v = ctx.val(lambda a=a: n_impr(B, a, "fi"))
            cells.append(DASH if v is None else pm_text(*v))
        lines.append("full information & & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def rl_compact_table(ctx):
    """Training conditions: DHGM greedy cost, paired differences of the
    DHGM actor, SAC, PPO and LTY from it, and the no-control and
    full-information costs, all on the same stream."""
    lines = [HEADER,
             r"\begingroup\setlength{\tabcolsep}{3pt}%",
             r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
             r" & & DHGM & \multicolumn{4}{c}{$\Delta J$ relative to DHGM greedy} & no & full\\",
             r"\cmidrule(lr){4-7}",
             r" & Initial belief & greedy & DHGM actor & SAC & PPO & LTY & control & info.\\",
             r"\midrule"]
    for bi, B in enumerate(RL_BENCH):
        if bi:
            lines.append(r"\addlinespace")
        for i, cond in enumerate(("a0", "a1")):
            J = {p: ctx.val(lambda p=p: crl_pol(B, cond, p)["J"]) for p in ("greedy", "zero", "fullinfo")}
            dJ = {p: ctx.val(lambda p=p: entry(crl_pol(B, cond, p), "results_rl/compare_rl.json", "dJ_vs_greedy"))
                  for p in ("actor",) + ALGS}
            cells = [fmt(J["greedy"], lambda v: f"{v:.3f}")]
            cells += [DASH if dJ[p] is None else rl_dj_text(p, dJ[p]) for p in ("actor", "sac", "ppo", "lty")]
            cells += [fmt(J[p], lambda v: f"{v:.3f}") for p in ("zero", "fullinfo")]
            lines.append(f"{B if i == 0 else ''} & {BELIEF_RL[B][i]} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"\endgroup"]
    return "\n".join(lines) + "\n"


def rl_transfer_table(ctx):
    pols = ["greedy", "actor", "sac1", "sac2", "ppo1", "ppo2", "lty1", "lty2", "zero", "fullinfo"]
    lines = [HEADER,
             r"\begingroup\setlength{\tabcolsep}{3.5pt}%",
             r"\begin{tabular}{@{}llrrrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{DHGM} & \multicolumn{2}{c}{SAC trained at} & \multicolumn{2}{c}{PPO trained at}"
             r" & \multicolumn{2}{c}{LTY trained at} & no & full\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r" & Evaluated at & greedy & actor & belief 1 & belief 2 & belief 1 & belief 2 & belief 1 & belief 2"
             r" & control & info.\\",
             r"\midrule"]
    for bi, B in enumerate(RL_BENCH):
        if bi:
            lines.append(r"\addlinespace")
        for v, (cond, lab) in enumerate(conds(B)):
            cells = []
            for pol in pols:
                J = ctx.val(lambda pol=pol: crl_pol(B, cond, pol)["J"])
                s = fmt(J, lambda x: f"{x:.3f}")
                if pol[-1] in "12" and v == int(pol[-1]) - 1 and J is not None:
                    s = r"\underline{" + s + "}"
                cells.append(s)
            if v < 2:
                lab = f"{lab} (belief {v + 1})"
            lines.append(f"{B if v == 0 else ''} & {lab} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"\endgroup"]
    return "\n".join(lines) + "\n"


def compute_table(ctx):
    """Training minutes: DHGM greedy and actor-critic Hermite networks
    (tensor Hermite on M2; one each per benchmark) and the single SAC, PPO
    and LTY run per initial belief (checkpoint evaluation excluded)."""
    lines = [HEADER,
             r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{8}{c}{Training time (minutes)}\\", r"\cmidrule(l){2-9}",
             r" & \multicolumn{2}{c}{DHGM} & \multicolumn{2}{c}{SAC} & \multicolumn{2}{c}{PPO}"
             r" & \multicolumn{2}{c}{LTY}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r"Benchmark & greedy & actor & belief 1 & belief 2 & belief 1 & belief 2 & belief 1 & belief 2\\",
             r"\midrule"]
    steps = {}
    for B in RL_BENCH:
        cells = [fmt(ctx.val(lambda m=m: dhgm_minutes(B, m)), minutes) for m in MODES]
        for alg in ("sacb", "rppo"):
            for a in (0, 1):
                v = ctx.val(lambda alg=alg, a=a: rl_minutes(alg, B, a))
                cells.append(DASH if v is None else minutes(v[0]))
                if v is not None:
                    steps.setdefault(B, set()).add(v[1])
        cells += [fmt(ctx.val(lambda a=a: lty_minutes(B, a)), minutes) for a in (0, 1)]
        lines.append(f"{B} & " + " & ".join(cells) + r"\\")
    # environment transitions per RL run, grouped by benchmark (3T x 10^6;
    # the runs overshoot the budget by less than one rollout of 256
    # parallel episodes, so two significant figures, rounded down)
    def sig2(s):
        e = int(math.floor(math.log10(s)))
        return (s // 10 ** (e - 1)) * 10 ** (e - 1)
    groups = {}
    for B in RL_BENCH:
        for s in {sig2(s) for s in steps.get(B, ())}:
            groups.setdefault(s, []).append(B)
    if groups:
        def sci_int(s):
            e = int(math.floor(math.log10(s)))
            return f"${s / 10 ** e:g}\\times10^{{{e}}}$"
        txt = "; ".join(f"{sci_int(s)} ({', '.join(bs)})" for s, bs in sorted(groups.items()))
    else:
        txt = DASH
    epochs = {ctx.val(lambda B=B, a=a: lty_get(B, f"a{a}", "train", "epochs")) for B in RL_BENCH for a in (0, 1)}
    ep = f"{epochs.pop()}" if len(epochs) == 1 and None not in epochs else DASH
    lines += [r"\midrule",
              r"RL transitions per run & \multicolumn{8}{r}{" + txt + r"}\\",
              r"LTY epochs per run & \multicolumn{8}{r}{" + ep
              + r", each on a batch of 128 particle systems of $1024$ particles}\\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


TABLES = {
    "acc_uncontrolled.tex": acc_uncontrolled_table,
    "acc_g2.tex": lambda ctx: acc_controlled_table(ctx, "G2"),
    "acc_g3.tex": lambda ctx: acc_controlled_table(ctx, "G3"),
    "g_closed_loop.tex": g_closed_loop_table,
    "nonlinear_cl.tex": nonlinear_cl_table,
    "rl_compact.tex": rl_compact_table,
    "rl_transfer.tex": rl_transfer_table,
    "compute.tex": compute_table,
}


# ---------------------------------------------------------------- prose checks
def register_claims(C, wins):
    """(description, thunk -> (ok, detail)); a thunk may raise Missing."""
    crl_src = "results_rl/compare_rl.json"

    def c_stream():
        ns = {B: roll(B)["config"]["n_roll"] for B in CTL_G + CTL_N}
        for B in RL_BENCH:
            for cond, _ in conds(B):
                ns[f"{B}/{cond}"] = entry(crl(), crl_src, "benchmarks", B, "conditions", cond, "stream", "n_roll")
        bad = {k: v for k, v in ns.items() if v != N_EPISODES}
        return not bad, f"streams with n_roll != {N_EPISODES}: {bad}" if bad else "all 50,000"
    C.append(("every closed-loop stream has 50,000 episodes (s5, appF, appH)", c_stream))

    def c_anchors():
        bad = []
        for B in CTL_G + CTL_N:
            for a in (0, 1):
                anc = roll_anchor(B, a)["anchor"]
                want = ANCHOR[B][a]
                if want is None:
                    ok = anc["kind"] == "mix"
                else:
                    ok = anc["kind"] == "gauss" and anc["m0"] == want[0] and anc["v0"] == want[1]
                if not ok:
                    bad.append((B, a, anc))
        return not bad, f"unexpected anchors {bad}" if bad else "beliefs match the table labels"
    C.append(("rollout initial beliefs match the belief labels of the tables", c_anchors))

    def c_gaps_rl():
        out = {(B, a): g_gap(B, a, "exact/hermite") for B in CTL_G for a in (0, 1)}
        ok = all(abs(g) < 2 * se for g, se in out.values())
        return ok, "; ".join(f"{B} belief {a + 1}: {g:+.3f}% (se {se:.3f}%)" for (B, a), (g, se) in out.items())
    C.append(("on G2 and G3 the Hermite greedy policy attains V^ref within sampling error at both "
              "beliefs (s6c)", c_gaps_rl))

    def c_slice():
        F = g2_slice()
        m = F["m"]
        lo, hi = (float(x) for x in F["mean_range"])
        ev = tuple(float(x) for x in F["eval_mean_range"])
        span = (float(m.min()), float(m.max()))
        # hatched bands |m| > 2: the training range equals the evaluation range [-2, 2] and the
        # plotted means extend beyond it on both sides
        ok = (lo, hi) == ev == (-2.0, 2.0) and span[0] < lo and span[1] > hi
        return ok, f"plotted means {span}, training range {(lo, hi)}, evaluation range {ev}"
    C.append(("G2 slice: panel (d) hatches |m| > 2, outside the training range [-2, 2] (= evaluation "
              "range) (appE)", c_slice))

    def map_errs():
        """Mean value error of every map on the six benchmarks of fig:error-map (1-d map names;
        on M1 the tensor dictionary of the same family; G2/G3 greedy critics)."""
        out = {}
        for B in ("G1", "A1", "B1", "M1", "G2", "G3"):
            if B == "M1":
                out[B] = {n: unc_acc("M1", t)["err"] for n, t in TENSOR_OF.items()}
            elif B in CTL_G:
                out[B] = {n: ctl_acc(B, "exact", n)["err"] for n in FEATS}
            else:
                out[B] = {n: unc_acc(B, n)["err"] for n in FEATS}
        return out

    def c_leaders():
        E = map_errs()
        lead = {B: min(e, key=e.get) for B, e in E.items()}
        want = {"G1": "mixture", "A1": "hermite", "B1": "cdf", "M1": "hermite", "G2": "cdf", "G3": "cdf"}
        worst = {n: max(E[B][n] / min(E[B].values()) for B in E if n in E[B]) for n in FEATS}
        within = sorted(n for n, r in worst.items() if r < 10)
        core = [E["G2"][n] for n in ("hermite", "mixture", "fourier", "cdf")]
        spread = max(core) / min(core)
        ok = lead == want and within == ["fourier", "hermite"] and worst["hermite"] < 3 and spread < 1.2
        return ok, (f"leaders {lead}; G2 core-map spread {spread:.3f}; largest ratio to the best map per map: "
                    + ", ".join(f"{n} {r:.1f}" for n, r in sorted(worst.items(), key=lambda t: t[1])))
    C.append(("Gaussian RBF leads on G1, Hermite on A1, M1, smoothed CDF on B1, G2, G3, the four core "
              "maps within 20% of each other on G2; Hermite within a factor of three of the best map on "
              "every benchmark, Fourier the only other map within a factor of ten (s6a)", c_leaders))

    def c_best_range():
        E = map_errs()
        best = {B: min(e.values()) for B, e in E.items()}
        lo, hi = min(best, key=best.get), max(best, key=best.get)
        ok = (lo, hi) == ("G1", "G2") and min(E["G1"], key=E["G1"].get) == "mixture" \
            and min(E["G2"], key=E["G2"].get) == "cdf"
        return ok, f"best map error smallest on {lo}, largest on {hi}: " + \
            ", ".join(f"{B} {100 * x:.3g}%" for B, x in best.items())
    C.append(("the best-map error ranges from Gaussian RBF on G1 to smoothed CDF on G2 (s6a)", c_best_range))

    def c_fifty():
        out, ok = [], True
        # (argmin maps named in the text, ratio range): "about forty" and "sixty-five times"
        for q, keys, (lo, hi) in (("err", ("cdf", "cdf"), (35, 45)), ("ctrl", ("mixture", "cdf"), (55, 75))):
            e2 = {n: ctl_acc("G2", "exact", n)[q] for n in FEATS}
            e3 = {n: ctl_acc("G3", "exact", n)[q] for n in FEATS}
            b2, b3 = min(e2, key=e2.get), min(e3, key=e3.get)
            r = e2[b2] / e3[b3]
            ok &= (b2, b3) == keys and lo < r < hi
            out.append(f"{q}: G2 {b2} / G3 {b3} = {r:.1f}")
        return ok, "; ".join(out)
    C.append(("G2 best greedy value and control errors are about forty and sixty-five times those of G3 "
              "(smoothed CDF against smoothed CDF; Gaussian RBF against smoothed CDF) (s6b)", c_fifty))

    def c_ctrl_ratio():
        r = [ctl_acc(B, m, n)["ctrl"] / ctl_acc(B, m, n)["err"] for B in CTL_G for m in MODES for n in FEATS]
        med = float(np.median(r))
        return 5 < med < 20, f"median control/value error ratio {med:.1f} (quartiles " \
            f"{np.percentile(r, 25):.1f}, {np.percentile(r, 75):.1f})"
    C.append(("on G2/G3 the mean control error is typically about an order of magnitude larger than the mean "
              "value error (s6b)", c_ctrl_ratio))

    def c_near():
        gaps = {(B, a, m, n): g_gap(B, a, f"{m}/{n}")[0] for B in CTL_G for a in (0, 1) for m in MODES
                for n in FEATS}
        near = {B: sum(abs(g) < 1 for k, g in gaps.items() if k[0] == B) for B in CTL_G}
        tot = {B: sum(k[0] == B for k in gaps) for B in CTL_G}
        ok = sum(near.values()) > sum(tot.values()) / 2 and all(near[B] > tot[B] / 2 for B in CTL_G)
        return ok, "policy gaps within 1% of V^ref: " + ", ".join(f"{B} {near[B]} of {tot[B]}" for B in CTL_G)
    C.append(("most learned G2/G3 controls achieve near-identical rollout performance (more than half of the "
              "policy gaps within 1% of V^ref, on G2 and on G3) (s6b)", c_near))

    def c_g2_lmom_seed():
        r0 = rec("results_g2/job_wquant.json")
        r1 = rec("results_g2/job_wquant_actor.json")
        return r0.get("seed") == 1 and r1.get("seed") == 1, f"G2 L-moment seeds {r0.get('seed')}, {r1.get('seed')}"
    C.append(("G2 L-moment networks use seed 1 (footnote, s6a)", c_g2_lmom_seed))

    def c_g2_cl():
        out = {(n, a): g_gap("G2", a, f"exact/{n}") for n in ("fourier", "hermite") for a in (0, 1)}
        ok = all(abs(g) < 2 * se for g, se in out.values())
        return ok, "; ".join(f"{n} belief {a + 1}: {g:+.2f}% (se {se:.2f}%)" for (n, a), (g, se) in out.items())
    C.append(("G2 greedy Fourier and Hermite gaps are within two standard errors of zero at both beliefs "
              "(s6b)", c_g2_cl))

    def c_b2_all():
        z = [x / s for a in (0, 1) for x, s in (n_impr("B2", a, f"{m}/{n}") for m, n in dhgm_rows("B2", a))]
        return min(z) > 5, f"smallest improvement / s.e. on B2: {min(z):.1f}"
    C.append(("every B2 policy improves on no control by many standard errors (s6b)", c_b2_all))

    def c_b2_frac():
        f0, f1 = frac_vals("B2", 0), frac_vals("B2", 1)
        ok = max(f0.values()) < min(f1.values()) and min(f1.values()) > 0.5
        return ok, (f"B2 N(0,0.5): {min(f0.values()):.3f}..{max(f0.values()):.3f}; N(1.5,0.25): "
                    f"{min(f1.values()):.3f}..{max(f1.values()):.3f}")
    C.append(("B2: N(1.5,0.25) closes most of the gap and more than N(0,0.5) (s6b)", c_b2_frac))

    def c_m2():
        d0 = {(m, n): n_impr("M2", 0, f"{m}/{n}") for m, n in dhgm_rows("M2", 0)}
        d1 = {(m, n): n_impr("M2", 1, f"{m}/{n}") for m, n in dhgm_rows("M2", 1)}
        f0 = frac_vals("M2", 0)
        sig = [k for k, (x, s) in d1.items() if x > 2 * s]
        lo = min(f0, key=f0.get)
        ok = all(x0 > 0 for x0, _ in d0.values()) and len(sig) == len(d1) == 6
        return ok, (f"M2 belief 1 all > 0: {all(x0 > 0 for x0, _ in d0.values())}, lowest fraction {lo}; "
                    f"belief 2 significant: {len(sig)} of {len(d1)}")
    C.append(("M2: every policy improves at N(0,I); at the mixture all six improve significantly (s6b)", c_m2))

    def c_a2():
        out, ok = [], True
        for a in (0, 1):
            core = [n_frac("A2", a, f"{m}/{n}")[0] for m in MODES for n in A2_CORE]
            lag = [n_frac("A2", a, f"{m}/{n}")[0] for m in MODES for n in A2_LAG]
            ok &= max(lag) < min(core)
            out.append(f"belief {a + 1}: core {min(core):.3f}..{max(core):.3f}, lagging max {max(lag):.3f}")
        worse = {n: n_impr("A2", 1, f"exact/{n}") for n in A2_LAG}
        ok &= all(x < -2 * s for x, s in worse.values())
        out.append("mixture greedy " + ", ".join(f"{n} {x:+.3f} (se {s:.3f})" for n, (x, s) in worse.items()))
        return ok, "; ".join(out)
    C.append(("A2: the core maps and L-moment close more of the gap than moments, square-root, "
              "local entropy, whose greedy policies cost more than no control at the mixture (s6b)", c_a2))

    def c_wins():
        w, n = wins()
        return w == n == 10, f"{w} of {n}"
    C.append(("greedy DHGM beats SAC, PPO and LTY at all ten training conditions (s6c, abstract, s1, s7)",
              c_wins))

    def c_margin():
        rel = {}
        for B in RL_BENCH:
            for i, cond in enumerate(("a0", "a1")):
                g = crl_pol(B, cond, "greedy")["J"]
                for k in ("sac", "ppo"):
                    rel[(B, i, k)] = crl_pol(B, cond, k)["dJ_vs_greedy"]["mean"] / g
                rel[(B, i, "lty")] = lty_rel_margin(B, cond)
        # i = 0: N(0,0.5) (key RL.B2.1.*), i = 1: N(1.5,0.25) (key RL.B2.2.*)
        ok, out = True, []
        for k in ("sac", "ppo", "lty"):
            other = max(v for kk, v in rel.items() if kk[2] == k and kk[0] != "B2")
            arg = max((kk for kk in rel if kk[2] == k and kk[0] != "B2"), key=rel.get)
            ok &= min(rel[("B2", 0, k)], rel[("B2", 1, k)]) > other
            out.append(f"{k}: B2 {100 * rel[('B2', 0, k)]:.1f}% / {100 * rel[('B2', 1, k)]:.1f}%, "
                       f"next {arg[0]} belief {arg[1] + 1} {100 * other:.1f}%")
        return ok, "; ".join(out)
    C.append(("RL margins relative to greedy DHGM are largest on B2, at both beliefs, for SAC, PPO and LTY (s6c)",
              c_margin))

    def c_m2_rl():
        out, ok = [], True
        for cond in ("a0", "a1"):
            p = entry(crl_pol("M2", cond, "ppo"), crl_src, "dJ_vs_u0")
            s = entry(crl_pol("M2", cond, "sac"), crl_src, "dJ_vs_u0")
            lt = entry(crl_pol("M2", cond, "lty"), crl_src, "dJ_vs_u0")
            u = max(entry(crl_pol("M2", cond, "ppo"), crl_src, "usage", "u_abs_mean"))
            same = f"{crl_pol('M2', cond, 'ppo')['J']:.3f}" == f"{crl_pol('M2', cond, 'zero')['J']:.3f}"
            ok &= (same and abs(p["mean"]) < 5e-4 and u < 0.01 and s["mean"] > 2 * s["se"]
                   and lt["mean"] > 2 * lt["se"])
            out.append(f"M2 {cond}: PPO - J0 {p['mean']:+.5f}, max mean |u| {u:.4f}; SAC - J0 "
                       f"{s['mean']:+.4f} (se {s['se']:.4f}); LTY - J0 {lt['mean']:+.4f} (se {lt['se']:.4f})")
        return ok, "; ".join(out)
    C.append(("M2: no baseline improves appreciably on no control -- the kept PPO checkpoints apply almost no "
              "control and match its cost to three decimals, SAC and LTY cost more at both M2 beliefs (s6c)",
              c_m2_rl))

    def c_third():
        mx = max(entry(crl_pol(B, c, p), crl_src, "frac_closed", "mean")
                 for B in ("A2", "M2") for c in ("a0", "a1") for p in ("greedy", "actor") + ALGS)
        return mx <= 0.4, f"largest gap fraction on A2/M2 in tab:rl: {mx:.3f}"
    C.append(("on A2 and M2 no policy closes more than about a third of the gap (s6c)", c_third))

    def c_worst():
        norm = {}
        for B in RL_BENCH:
            for v, (cond, _) in enumerate(conds(B), start=1):
                for pol in ("sac1", "sac2", "ppo1", "ppo2", "lty1", "lty2"):
                    if cond == f"a{int(pol[-1]) - 1}":
                        continue
                    norm[(B, v, pol)] = crl_pol(B, cond, pol)["norm_cost"]["mean"]
        arg = max(norm, key=norm.get)
        # "a margin about twice the gap": normalized cost - 1 in [1.8, 2.4]
        ok = arg == ("M2", 4, "sac1") and 2.8 <= norm[arg] <= 3.4
        return ok, f"worst away case {arg} with normalized cost {norm[arg]:.2f}"
    C.append(("the worst transfer case (normalized cost about 3) is SAC trained on M2 at N(0,I), evaluated at "
              "N((0,-1),0.0625I) (s6c)", c_worst))

    def c_config():
        out = []
        for B in RL_BENCH:
            for a in (0, 1):
                for alg, want in RL_CONFIG.items():
                    got = curve(f"{alg}_{B}_a{a}_s0")["args"]
                    want = dict(want, seed=0, buffer_size=got.get("steps")) if alg == "sacb" \
                        else dict(want, seed=0)
                    out += [f"{alg}_{B}_a{a}: {k} = {got.get(k)!r} != {v!r}"
                            for k, v in want.items() if got.get(k) != v]
        return not out, "; ".join(out) or "all 20 runs use the settings of tab:appH-config"
    C.append(("RL runs use the settings of tab:appH-config (SAC lr 1e-3, target entropy -q, replay = "
              "budget; PPO lr 3e-4, no entropy bonus; discount 1; seed 0) (appH)", c_config))

    def c_lty_curves():
        out, ok = [], True
        want = sorted({int(round(e)) for e in np.geomspace(LTY_CONFIG["epochs"] / 150, LTY_CONFIG["epochs"], 30)})
        for B in RL_BENCH:
            for a in (0, 1):
                d = lty_curve(B, a)
                ep = [r["epoch"] for r in d["records"]]
                if ep != want or d["n_eval"] != 512 or d["eval_seeds"] != curve(f"sacb_{B}_a{a}_s0")["eval_seeds"]:
                    ok = False
                    out.append(f"lty_{B}_a{a}: epochs {ep[:3]}..., n_eval {d['n_eval']}, seeds {d['eval_seeds']}")
                rp = d["repro"]
                if rp["params_max_abs_diff"] > 1e-10 or rp["selection_cost_max_abs_diff"] > 1e-9:
                    ok = False
                    out.append(f"lty_{B}_a{a}: snapshot run differs from the run of record {rp}")
                k = min(d["records"], key=lambda r: r["J"])
                if k["epoch"] != d["kept"]["epoch"]:
                    ok = False
                    out.append(f"lty_{B}_a{a}: kept {d['kept']['epoch']} is not the lowest ({k['epoch']})")
        return ok, "; ".join(out) or ("30 snapshots at epochs 20..3000 (RL grid), 512-episode RL selection streams, "
                                      "snapshot runs reproduce the runs of record, lowest kept")
    C.append(("LTY: 30 log-spaced snapshots evaluated on the RL selection streams, lowest kept; the snapshot runs "
              "reproduce the runs of record (appH)", c_lty_curves))

    def c_curves():
        out = []
        for B in RL_BENCH:
            for a in (0, 1):
                for alg in ("sacb", "rppo"):
                    d = curve(f"{alg}_{B}_a{a}_s0")
                    if d["num_timesteps"] < 3e6 * d["T"] * 0.999 or len(d["records"]) != 30 \
                            or d["args"].get("n_eval") != 512:
                        out.append(f"{alg}_{B}_a{a}: {d['num_timesteps']} steps, {len(d['records'])} "
                                   f"records, n_eval {d['args'].get('n_eval')}")
        return not out, "; ".join(out) or "budgets 3T x 10^6, 30 checkpoints, 512-episode selection"
    C.append(("RL budgets 3T x 10^6 with 30 checkpoints (appH)", c_curves))

    def c_crn():
        bad = []
        for B in RL_BENCH:
            for a, cond in ((0, "a0"), (1, "a1")):
                for pol, leg in (("zero", "u0"), ("fullinfo", "fi"), ("greedy", f"exact/{DHGM_LIFT[B]}"),
                                 ("actor", f"actor/{DHGM_LIFT[B]}")):
                    x, y = crl_pol(B, cond, pol)["J"], roll_leg(B, a, leg)["J"]
                    if x != y:
                        bad.append((B, cond, pol, x, y))
        return not bad, f"compare_rl vs rollout mismatches: {bad}" if bad else "identical"
    C.append(("compare_rl u0/fi/DHGM costs at the training beliefs equal the rollout JSONs", c_crn))

    # ---- LTY's direct particle method (compare_lty.json)
    def c_lty_pair():
        bad = [f"compare_lty lists missing parts {clty()['missing']}"] if clty().get("missing") else []
        for B in RL_BENCH:
            cs = sorted(entry(clty(), LTY_REL, "benchmarks", B, "conditions"))
            if cs != ["a0", "a1"]:
                bad.append(f"{B}: conditions {cs}, not the two training beliefs")
            for a, cond in ((0, "a0"), (1, "a1")):
                cb = entry(crl(), crl_src, "benchmarks", B, "conditions", cond)
                lc, leg, gl = lty_cond(B, cond), lty_leg(B, cond), lty_get(B, cond, "greedy")
                g = crl_pol(B, cond, "greedy")
                # the kept checkpoint: the same policy and the same costs in both files
                kc, rl_leg = lty_curve(B, a)["kept"], crl_pol(B, cond, "lty")
                if not (leg.get("ckpt_sha256") == rl_leg.get("score_fp", {}).get("ckpt_sha256")
                        == kc["ckpt_sha256"] == lty_get(B, cond, "kept", "ckpt_sha256")):
                    bad.append(f"{B} {cond}: compare_lty, compare_rl and the curve keep different checkpoints")
                if leg["J"] != rl_leg["J"] or leg["se"] != rl_leg["se"]:
                    bad.append(f"{B} {cond}: LTY cost {leg['J']} (compare_lty) != {rl_leg['J']} (compare_rl)")
                if leg.get("n") != N_EPISODES:
                    bad.append(f"{B} {cond}: {leg.get('n')} episodes, not {N_EPISODES}")
                if lc.get("seeds") != cb["seeds"] or lc.get("anchor") != cb["anchor"]:
                    bad.append(f"{B} {cond}: seeds/anchor differ from compare_rl")
                bad += [f"{B} {cond}: stream {k} {lc.get('stream', {}).get(k)} != {cb['stream'][k]}"
                        for k in ("n_roll", "n_particles", "n_steps", "u_every", "steps_per_unit")
                        if lc.get("stream", {}).get(k) != cb["stream"][k]]
                if (gl.get("leg") != rl_leg_name(B, "greedy") or gl["J"] != g["J"]
                        or gl.get("ckpt_sha256") != g.get("ckpt_sha256")):
                    bad.append(f"{B} {cond}: paired with another DHGM greedy leg")
                for key, pol in (("dJ_vs_greedy", "greedy"), ("dJ_vs_u0", "zero"), ("dJ_vs_fi", "fullinfo")):
                    ref = crl_pol(B, cond, pol)["J"]
                    if abs(leg["J"] - entry(leg, LTY_REL, key, "mean") - ref) > 1e-9 * abs(ref):
                        bad.append(f"{B} {cond}: J - {key} != compare_rl {pol} J")
                crn = lty_get(B, cond, "crn_identity")
                if not (crn.get("u0") or {}).get("bitwise") or not all(v.get("bitwise") for v in crn.values()):
                    bad.append(f"{B} {cond}: CRN identity {crn}")
        return not bad, "; ".join(bad) or ("50,000 episodes; seeds, beliefs, streams and the DHGM greedy leg (cost, "
                                           "checkpoint) as in compare_rl; the u0 leg recomputed bitwise on all ten "
                                           "streams; the kept checkpoint's cost identical in compare_rl")
    C.append(("LTY legs are scored on the 50,000-episode compare_rl streams, paired with its DHGM greedy, "
              "no-control and full-information legs; the no-control leg recomputed bitwise on every stream "
              "(s6c, appH)", c_lty_pair))

    def c_lty_time():
        lt = [lty_minutes(B, a) for B in RL_BENCH for a in (0, 1)]
        rl = [rl_minutes(alg, B, a)[0] for alg in ("sacb", "rppo") for B in RL_BENCH for a in (0, 1)]
        return max(lt) < min(rl), f"LTY {min(lt):.1f}..{max(lt):.1f} min; SAC/PPO {min(rl):.1f}..{max(rl):.1f} min"
    C.append(("every LTY run trains faster than every SAC and PPO run (s6c)", c_lty_time))

    def c_lty_config():
        meth = entry(clty(), LTY_REL, "method")
        text = " ".join(str(v) for v in meth.values())
        bad = [f"method record lacks {s!r}" for s in LTY_CONFIG["method_text"] if s not in text]
        bad += [f"{k} {meth.get(k)!r} != {LTY_CONFIG[k]!r}" for k in ("particles_N", "euler_dt", "decision_every",
                                                                      "dtype") if meth.get(k) != LTY_CONFIG[k]]
        mem = entry(clty(), LTY_REL, "memory")
        if mem.get("N") != LTY_CONFIG["particles_N"] or mem.get("dtype") != LTY_CONFIG["dtype"]:
            bad.append(f"memory table at N = {mem.get('N')}, {mem.get('dtype')}")
        w, m, h = LTY_CONFIG["width"], LTY_CONFIG["latent"], LTY_CONFIG["hidden"]
        for B in RL_BENCH:
            n = 2 if B == "M2" else 1
            q = len(entry(clty(), LTY_REL, "benchmarks", B, "control_names"))
            per = sum(a * b + b for a, b in zip([n + 2] + [w] * h, [w] * h + [m]))     # Phi1
            per += sum(a * b + b for a, b in zip([m] + [w] * h, [w] * h + [q]))        # Phi2
            for cond in ("a0", "a1"):
                t, s = lty_get(B, cond, "train"), lty_get(B, cond, "stream")
                T = s["n_steps"] / s["steps_per_unit"]
                if (t["epochs"] != LTY_CONFIG["epochs"]
                        or t["n_dec"] != round(LTY_CONFIG["decisions_per_unit"] * T)
                        or t["n_params"] != t["n_dec"] * per):
                    bad.append(f"{B} {cond}: epochs {t['epochs']}, {t['n_dec']} networks, {t['n_params']} "
                               f"parameters (want {round(100 * T)} x {per})")
        return not bad, "; ".join(bad) or ("N = 1024; widths 32/latent 10/two hidden layers (parameter counts), "
                                           "100T networks, 3000 epochs, Adam 1e-3, batch 128, tanh, clip, "
                                           "no resampling, discount 0.1, selection of 30 snapshots")
    C.append(("LTY runs use the settings of tab:appH-config (N = 1024, one DeepSets network per decision with "
              "width 32, latent 10, two hidden layers, tanh; Adam 1e-3, batch 128, 3000 epochs, 30 snapshots "
              "selected as the RL checkpoints; no resampling) (appH)", c_lty_config))


# ---------------------------------------------------------------- output
def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def used_names():
    r"""The \res keys and \BENCH macros that the paper's sources use, comments stripped."""
    files = [PAPER / "dhgm_poc_revised.tex", *sorted((PAPER / "sections").glob("*.tex"))]
    text = "\n".join(re.sub(r"(?<!\\)%.*", "", f.read_text()) for f in files)
    return set(re.findall(r"\\res\{([^}]*)\}", text)), set(re.findall(r"\\(BENCH[A-Za-z]+)", text))


def evaluate(reg, names):
    out, missing, unknown = {}, {}, []
    for n in sorted(names):
        if n not in reg.items:
            unknown.append(n)
            continue
        try:
            out[n] = unsigned_zero(reg.items[n][0]())
        except Missing as e:
            missing[n] = e
    return out, missing, unknown


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--partial", action="store_true", help="write what exists; list the missing keys")
    ap.add_argument("--list", action="store_true", help="list the used keys/macros, their sources and status")
    ap.add_argument("--strict-claims", action="store_true", help="failing prose checks are fatal")
    ap.add_argument("--code", help="results tree (default code/; env DHGM_CODE_DIR)")
    ap.add_argument("--paper", help="paper folder (default paper_poc_revised/; env DHGM_PAPER_DIR)")
    ap.add_argument("-v", action="store_true", help="print every written value")
    args = ap.parse_args(argv)
    set_dirs(args.code, args.paper)

    stale = stale_training_records()
    if stale:
        raise SystemExit("[make_tables] training records on another measure "
                         "(stale: retrain or delete):\n  " + "\n  ".join(stale))

    R, M = Registry(), Registry()
    register_keys(R)
    wins = register_macros(M)
    keys_used, macros_used = used_names()
    K, kmiss, kunknown = evaluate(R, keys_used)
    Mv, mmiss, munknown = evaluate(M, macros_used)

    ctxs, bodies = {}, {}
    for name, fn in TABLES.items():
        ctxs[name] = Ctx()
        bodies[name] = fn(ctxs[name])

    if args.list:
        for kind, reg, used, vals, miss in (("key", R, keys_used, K, kmiss), ("macro", M, macros_used, Mv, mmiss)):
            for n in sorted(used):
                src = reg.items[n][1] if n in reg.items else "NO PRODUCER"
                st = vals.get(n) if n in vals else (f"MISSING {miss[n]}" if n in miss else "UNKNOWN")
                print(f"{kind:5s} {n:32s} {src:58s} {st}")
        for name, ctx in ctxs.items():
            print(f"table {name:28s} " + ("ok" if not ctx.missing else
                                          f"waits for {len(ctx.missing)} artifacts/entries"))
        return 0

    # ---- what is missing, grouped by artifact
    waits = {}
    for n, e in list(kmiss.items()) + list(mmiss.items()):
        waits.setdefault(f"{e.what} ({e.why})", []).append(n)
    for name, ctx in ctxs.items():
        for what, why in ctx.missing.items():
            waits.setdefault(f"{what} ({why})", []).append(f"tables/{name}")
    unknown = kunknown + munknown
    if unknown:
        raise SystemExit(f"[make_tables] the paper uses names without a producer: {unknown}")
    if waits and not args.partial:
        print("[make_tables] missing artifacts (run with --partial to write what exists):")
        for w, names in sorted(waits.items()):
            print(f"  {w}: {', '.join(sorted(names)[:8])}{' ...' if len(names) > 8 else ''}")
        raise SystemExit(f"[make_tables] {len(kmiss)} keys, {len(mmiss)} macros and "
                         f"{sum(bool(c.missing) for c in ctxs.values())} tables wait for artifacts")

    # ---- write tables_poc.tex and the table bodies
    out = ["% tables_poc.tex -- generated by code/paper/make_tables.py; do not edit by hand.",
           f"% git commit: {git_commit()}",
           f"% results: {CODE}",
           "% Part 1: \\newcommand for the \\BENCH macros the paper uses.",
           "% Part 2: \\defres{key}{value} for the result keys the paper reads through \\res{key}."]
    if args.partial:
        out.append(f"% PARTIAL: {len(kmiss)} keys and {len(mmiss)} macros wait for artifacts "
                   f"(they print as ??key??):")
        for w, names in sorted(waits.items()):
            out.append(f"%   {w}: {', '.join(sorted(names))}")
    out.append("")
    for n in sorted(macros_used):
        body = Mv.get(n, r"\textbf{??" + n + "??}")
        out.append(f"\\newcommand{{\\{n}}}{{{body}}}")
    out.append("")
    for n in sorted(K):
        out.append(f"\\defres{{{n}}}{{{K[n]}}}")
    (PAPER / "tables_poc.tex").write_text("\n".join(out) + "\n")
    tdir = PAPER / "tables"
    tdir.mkdir(exist_ok=True)
    for name, body in bodies.items():
        (tdir / name).write_text(body)

    # ---- report
    print(f"wrote {PAPER / 'tables_poc.tex'}: {len(Mv)} of {len(macros_used)} macros, "
          f"{len(K)} of {len(keys_used)} keys ({len(R.items)} keys and {len(M.items)} macros known)")
    print(f"wrote {len(bodies)} tables in {tdir}/"
          + (f" ({sum(bool(c.missing) for c in ctxs.values())} with missing cells)" if args.partial else ""))
    if waits:
        print(f"[partial] waiting for {len(waits)} artifacts/entries:")
        for w, names in sorted(waits.items()):
            print(f"  {w}\n      -> {', '.join(sorted(names))}")
    if args.v:
        for n in sorted(Mv):
            print(f"  \\{n} = {Mv[n]}")
        for n in sorted(K):
            print(f"  {n} = {K[n]}")

    claims = []
    register_claims(claims, wins)
    failed = 0
    print("prose checks:")
    for desc, fn in claims:
        try:
            ok, detail = fn()
        except Missing as e:
            print(f"  [wait] {desc}  ({e.what})")
            continue
        failed += not ok
        print(f"  [{'ok' if ok else 'FAIL'}] {desc}: {detail}")
    if failed and args.strict_claims:
        raise SystemExit(f"[make_tables] {failed} prose checks failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
