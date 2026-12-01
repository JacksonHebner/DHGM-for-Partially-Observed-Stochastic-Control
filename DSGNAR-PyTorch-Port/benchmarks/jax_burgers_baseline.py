"""Headless JAX-reference Burgers baseline (double precision).

Mirrors examples/burgers_double_precision.ipynb of the reference repository;
used by benchmarks/run_comparison.sh. Requires the reference repo installed
in its venv (jax-reference/.venv). Configure via env vars SEED and OUT_JSON.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("MPLBACKEND", "Agg")

import json

import jax
import jax.numpy as jnp

import pinn
from pinn import operators as op, sampling

jax.config.update("jax_enable_x64", True)

X, T = 0, 1


class BurgersProblem(pinn.Problem):
    x_min, x_max, t_max = -1.0, 1.0, 1.0
    nu = 0.01
    problem_name = "Burgers"
    ref_path = pinn.reference_path("burgers")

    def __init__(self, *, n_pde, n_ic, n_bc=0):
        self.n_pde, self.n_ic, self.n_bc = n_pde, n_ic, n_bc

    def residual_fns(self):
        return {"pde": self.pde_residual, "ic": self.ic_residual}

    def pde_residual(self, model, coords):
        _u = lambda c: model(c)[0]
        u = _u(coords)
        ut = op.grad(_u, coords, T)
        ux = op.grad(_u, coords, X)
        uxx = op.grad2(_u, coords, X)
        return jnp.array([ut + u * ux - self.nu * uxx])

    def ic_residual(self, model, coords):
        return jnp.array([model(coords[:2])[0] - coords[2]])

    def samplers(self):
        return {"pde": sampling.interior(self.x_min, self.x_max),
                "ic": sampling.initial_line(self.x_min, self.x_max)}

    def analytical_ic(self, x):
        return -jnp.sin(jnp.pi * x)


cfg = pinn.RunConfig(
    dt=1.0,
    seed=int(os.environ.get("SEED", "0")),
    network=lambda key: pinn.SIREN(
        key, BurgersProblem, hidden_dims=(40, 40, 40, 40),
        periodic_bc=True, n_inputs=2, n_outputs=1),
    n_pde=2**15, n_ic=2**14,
    residual_sketch=2000, parameter_sketch=2000,
    batch_size=2**13, probe_batch_size=2**9,
    pde_weight=1e-2,
    log_every=10**9,
)

pinn.precompile64(BurgersProblem, cfg)
results = pinn.train64(BurgersProblem, cfg)

slab = results["slabs"][-1]
out = {
    "rel_l2": slab["rel_l2"]["u"],
    "wall_time": slab["wall_time"],
    "loss_hist": results["hists"]["loss"],
    "lambda_hist": results["hists"]["lambda"],
    "radius_hist": results["hists"]["radius"],
}
path = os.environ.get("OUT_JSON", "jax_burgers.json")
with open(path, "w") as f:
    json.dump(out, f, default=float)
print("FINAL:", {k: out[k] for k in ["rel_l2", "wall_time"]},
      "steps:", len(out["loss_hist"]))
