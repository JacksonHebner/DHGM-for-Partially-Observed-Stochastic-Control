# Deep Hilbert–Galerkin methods for partially observed control

The paper and the code behind it.

| Folder | Contents |
|---|---|
| [`paper_poc_revised/`](paper_poc_revised) | *Deep Hilbert–Galerkin Methods for Partially Observed Stochastic Control*: the solver, the benchmarks and the numerical study |
| [`code/`](code/README.md) | Implementation, saved results, and the generators of the paper's tables and figures (`code/paper/`) |
| [`DSGNAR-PyTorch-Port/`](DSGNAR-PyTorch-Port) | The DSGNAR optimizer used for training (bundled copy) |

## The paper

The paper folder is a self-contained LaTeX project: the main `.tex` (a
single file), `refs.bib`, the matching `.bbl`, `figures/`, `tables/` and
`tables_poc.tex`. Build with

```bash
latexmk -pdf dhgm_poc_revised.tex
```

from inside the folder.

- **Overleaf:** zip the folder and use *New Project → Upload Project*.
- **arXiv:** zip the folder without the compiled PDF. arXiv does not run
  BibTeX, so it uses the `.bbl`; rebuild locally after editing `refs.bib`
  so that the `.bbl` is current.

Every number, table body and figure of the paper is generated
from the saved results; do not edit `tables_poc.tex`, `tables/*.tex` or
`figures/*.pdf` by hand. Regenerate them with the scripts in `code/paper/`
(see [`code/README.md`](code/README.md#paper-tables-and-figures)).

## Installing the code

`pyproject.toml` pins the dependencies: Python 3.10+, NumPy 1.26.4,
SciPy 1.13.1, Matplotlib 3.9.2 and PyTorch 2.8.0, with Stable-Baselines3
and sb3-contrib 2.9.0 in the optional `rl` extra. The DSGNAR optimizer is
bundled in `DSGNAR-PyTorch-Port/` (MIT licence; the code of revision
`a84c5ace0ec6f60d2a786dcd0ef42e6a78530a70`, with comment and README
corrections only). Run the commands below from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126  # optional CUDA wheel
python -m pip install -e ./DSGNAR-PyTorch-Port
python -m pip install -e '.[rl]'
python code/dhgm_tests.py
```

The reported results were computed with Python 3.12.7 and PyTorch
2.8.0+cu126 on NVIDIA H100 GPUs. Run gaussmom, A2 and M2 training with
`TORCHDYNAMO_DISABLE=1` (eager execution). The large reference solutions
and the RL run directories are not in Git; the reference solvers and
`code/dhgm_rl_train.py` regenerate them.
