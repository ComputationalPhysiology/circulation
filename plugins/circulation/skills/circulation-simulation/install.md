# Installing circulation

circulation is pure Python (NumPy, pint and rich) and installs from PyPI on Linux, macOS and
Windows (its CI tests Python 3.11–3.13 on all three). Ask before installing anything.

```bash
python -m pip install circulation              # the models
python -m pip install "circulation[demos]"     # + matplotlib and scipy: figures, scipy integrators, calibration
```

On Windows use `py -m pip` if `python` is not on the path; the quoting is the same in PowerShell.
The `test` extra adds pytest, scipy and gotranx, `docs` the Jupyter Book tools. Avoid the `all`
extra in 0.4: it names extras (`plot`, `dev`) that do not exist, and pip only warns.
<!-- verified: the 0.4.0 wheel from PyPI: Requires-Python >=3.11, extras test/demos/docs/all, `all` lists circulation[plot] and circulation[dev], which no extra defines; regazzoni2020.ode is in the wheel -->

From a checkout (to run the examples, or for the latest changes):

```bash
git clone https://github.com/ComputationalPhysiology/circulation
cd circulation
python -m pip install -e ".[demos]"
```

## Checking what is installed

```bash
python -c "import circulation, circulation.regazzoni2020 as r; print(circulation.__file__, r.ODE_FILE.is_file(), hasattr(r, 'flat_ode_parameters'))"
```

The package has no `__version__`; check by feature. circulation 0.4 adds the `.ode` description of
Regazzoni2020 (`regazzoni2020.ODE_FILE`, `flat_ode_parameters`), which code generation and
fenicsx-pulse's monolithic coupling need; 0.3 has the same Python models without it. The printed
path says whether the package comes from a checkout (`.../src/circulation`) or from
site-packages. If something the plan needs is missing, upgrade
(`python -m pip install -U circulation`) after asking.
<!-- verified: v0.3.1's regazzoni2020.py has neither ODE_FILE nor flat_ode_parameters (git show v0.3.1), v0.4.0 has both; `circulation.__version__` raises AttributeError in 0.4.0 -->

## The optional pieces

| For | Needs | Check |
|---|---|---|
| `solve(method=...)` other than forward Euler, calibration | scipy | `python -c "import scipy"` |
| figures | matplotlib | `python -c "import matplotlib"` |
| code (UFL, Python, C) from the `.ode` file | gotranx ≥ 1.8 (needs Python ≥ 3.12 in its recent releases) | `python -c "import gotranx; print(gotranx.__version__)"` |
| 3D mechanics | dolfinx (container or conda, not pip) and fenicsx-pulse or simcardemsx | `python -c "import dolfinx, pulse"` |
| the Bestel models | nothing extra, but import the module itself: `from circulation import bestel` | |
<!-- verified: the UFL recipe in code-generation.md run against gotranx sources v1.7.0 (fails to parse the file's inline comments), v1.8.0, v2.0.0 and 2.10.0 (all three: UFL rhs equal to Regazzoni2020.rhs to 2.9e-14) -->
