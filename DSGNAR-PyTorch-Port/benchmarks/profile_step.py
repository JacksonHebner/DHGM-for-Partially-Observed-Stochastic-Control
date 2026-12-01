"""Per-phase timing of one DSGNAR step on the Burgers configuration.

Times the individual phases (sketch/Jacobian, SVD, secular solve, probe
evaluation, final evaluation) by replaying them outside the optimiser, plus
the true end-to-end `opt.step()` time. Use `--compile-mode off` to see the
eager baseline.

    python benchmarks/profile_step.py [--dtype float64] [--compile-mode auto]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_HERE, "..", "examples"))

from dsgnar import DSGNAR, SIREN
from dsgnar.sketch import make_count_sketch, make_srct, lift_srct
from dsgnar.subproblem import solve_secular, step_and_pred, svd_square
from burgers_double_precision import (ic_points, ic_residual, pde_residual,
                                      sample_pde_points)


def timeit(fn, sync, reps=5, warm=2):
    for _ in range(warm):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t0) / reps * 1000.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="float64",
                   choices=["float32", "float64"])
    p.add_argument("--compile-mode", default="auto")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    sync = (torch.cuda.synchronize if device.type == "cuda" else (lambda: None))

    gen = torch.Generator().manual_seed(0)
    model = SIREN(hidden_dims=(40, 40, 40, 40), n_inputs=2, n_outputs=1,
                  x_min=-1.0, x_max=1.0, periodic=True,
                  generator=gen).to(device=device, dtype=dtype)
    opt = DSGNAR(model, residual_sketch=2000, parameter_sketch=2000,
                 batch_size=2**13, n_probes=24,
                 compile_mode=args.compile_mode, seed=0)

    conds = [
        (pde_residual, sample_pde_points(2**15, gen, device, dtype)),
        (ic_residual, ic_points(2**14, device, dtype)),
    ]

    # Warm every kernel through two full steps.
    t0 = time.perf_counter()
    for _ in range(2):
        opt.step(conds, weights=[1e-2, 1.0])
    print(f"warm-up (2 steps incl. compile): {time.perf_counter()-t0:.1f}s")

    # End-to-end step timing.
    dt = timeit(lambda: opt.step(conds, weights=[1e-2, 1.0]), sync, reps=10)
    print(f"end-to-end opt.step: {dt:.1f} ms")

    # Phase replay.
    flat = opt._flat
    theta = flat.flatten()
    D = theta.shape[0]
    dgen = opt._generator(device)
    srct = make_srct(D, 2000, dtype=dtype, device=device, generator=dgen)

    phases = {}
    kerns = [opt._kernels_for(i, fn) for i, (fn, _) in enumerate(conds)]

    def sketch_phase():
        for (fn, pts), kern in zip(conds, kerns):
            for i in range(0, pts.shape[0], 2**13):
                b = pts[i:i + 2**13]
                cs = make_count_sketch(b.shape[0], 2000, 4, dtype=dtype,
                                       device=device, generator=dgen)
                kern.sketch(theta, b, srct, cs)
    phases["sketch (jac+SRCT+CS, 48k rows)"] = timeit(sketch_phase, sync)

    cs0 = make_count_sketch(2**13, 2000, 4, dtype=dtype, device=device,
                            generator=dgen)
    B, r_sk, _ = kerns[0].sketch(theta, conds[0][1][:2**13], srct, cs0)
    phases["svd (eigh route)"] = timeit(lambda: svd_square(B, "auto"), sync)

    U, S, V = svd_square(B, "auto")
    g = S * (U.T @ r_sk)
    radii = torch.as_tensor(np.geomspace(0.3, 3.0, 24), dtype=dtype,
                            device=device)
    phases["secular newton (24 probes)"] = timeit(
        lambda: solve_secular(S * S, g, radii, 25), sync)

    lams = solve_secular(S * S, g, radii, 25)
    steps_sk, _ = step_and_pred(S, g, V, lams)
    phases["lift (24 steps)"] = timeit(
        lambda: lift_srct(steps_sk, srct, D), sync)

    cand = theta.unsqueeze(0) + lift_srct(steps_sk, srct, D)

    def probe_phase():
        for (fn, pts), kern in zip(conds, kerns):
            kern.sumsq(cand, pts)
    phases["probe eval (24 x 48k)"] = timeit(probe_phase, sync)

    def final_phase():
        for (fn, pts), kern in zip(conds, kerns):
            kern.sumsq(cand[:1], pts)
    phases["final eval (1 x 48k)"] = timeit(final_phase, sync)

    total = 0.0
    for k, v in phases.items():
        print(f"  {k:36s} {v:8.1f} ms")
        total += v
    print(f"  {'sum of phases':36s} {total:8.1f} ms")


if __name__ == "__main__":
    main()
