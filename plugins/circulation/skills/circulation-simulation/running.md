# Running a model

## `solve`

```python
from pathlib import Path
from circulation.regazzoni2020 import Regazzoni2020

model = Regazzoni2020(outdir=Path("results-baseline"))  # a Path: a str fails
history = model.solve(num_beats=10, dt=1e-3, dt_eval=None, method="forward_euler")
```

- `num_beats` — whole beats of `1 / model.HR` s each. The right-hand side sees the **time within
  the beat** (it restarts at 0 every beat), which is fine for the periodic elastances and wrong
  for anything set at an absolute time ([gotchas.md](gotchas.md)).
- `T` — total time in s, one continuous clock. Use it for withdrawals, infusions, Zenker, and any
  pressure function of global time. Give one of `num_beats` and `T`.
- `dt` — step, s (default 1 ms). `dt_eval` — output spacing, s, a multiple of `dt` (default
  `dt`); choose one that divides the beat length.
- `method` — `"forward_euler"` (default), `"backward_euler"` (scipy's `root` each step), or any
  `scipy.integrate.solve_ivp` method name (`"RK45"`, `"LSODA"`, `"BDF"`, `"Radau"`, ...), each
  run from step to step. With the defaults all agree to 0.25 mL on the stroke volume; forward
  Euler is the fastest. Use the others only if forward Euler goes unstable for a stiff
  parameter set.
- `initial_state` — a dict by state name or an array in `state_names()` order, e.g. the
  `model.state` of an earlier run to continue from it.
- `checkpoint` — write the state files every this many seconds. The count restarts at each
  beat, and the files are also written at the first step of every beat and at the end, so
  `checkpoint=0` (the default) still writes them once per beat with `num_beats` (once at the
  start with `T`). For a long `num_beats` run that is many rewrites: use `T` if that matters.
<!-- verified: ThreeElementWindkessel with a counting callback_save_state, checkpoint=0: num_beats=3 wrote 4 times, T=2.0 wrote 2 times; Regazzoni2020(callback_save_state=print) raises TypeError (scratch script) -->
<!-- verified: Regazzoni2020 defaults, 5 beats at dt 1 ms: forward_euler 0.3 s SV 69.87, backward_euler 3.5 s 69.68, RK45 1.6 s 69.77, LSODA 1.0 s 69.72, BDF 1.7 s 69.70; T vs num_beats time seen by rhs measured in a scratch script (max 0.799 vs 31.999) -->

## The history

`solve` returns `model.history`, a dict of arrays, one value per output time: every state
(`state_names()`), every computed variable (`var_names()`), and `"time"`. For Regazzoni2020 the
PV loop of the left ventricle is `history["V_LV"]` against `history["p_LV"]`.

```python
import numpy as np

dt = 1e-3
n = int(round(1 / model.HR / dt))  # outputs per beat (dt_eval = dt)
V = np.asarray(history["V_LV"][-n:])
p = np.asarray(history["p_LV"][-n:])
Q_MV = np.asarray(history["Q_MV"][-n:])
EDV, ESV = V.max(), V.min()
SV = EDV - ESV
filling = np.flatnonzero(Q_MV > 1.0)  # mitral valve open (mL/s)
i_ed = filling[filling <= V.argmax()][-1]  # its last open sample before systole: end diastole
metrics = {
    "EDV [mL]": EDV,
    "ESV [mL]": ESV,
    "SV [mL]": SV,
    "EF": SV / EDV,
    "CO [L/min]": SV * model.HR * 60 / 1000,
    "p_LV max [mmHg]": p.max(),
    "EDP [mmHg]": p[i_ed],
    "p_AR_SYS [mmHg]": (max(history["p_AR_SYS"][-n:]), min(history["p_AR_SYS"][-n:])),
    "mean p_RA [mmHg]": np.mean(history["p_RA"][-n:]),
}
```

For the right ventricle use `V_RV`, `p_RV`, `Q_TV` and `p_AR_PUL`. Regazzoni2020's defaults
give EDV 136.8, ESV 67.0, SV 69.9 mL, EF 0.51, CO 5.2 L/min, LV peak 120 mmHg, EDP 16.4 mmHg,
aorta 119/80 mmHg, mean right atrial pressure 7.9 mmHg.

- **EDP is not the minimum LV pressure** (10 mmHg) and not the pressure at the largest volume
  (47.8 mmHg: the volume stays at its maximum through isovolumic contraction). Take it where the
  mitral valve closes, as above.
- **Central venous pressure is the mean `p_RA`** (7.9 mmHg). `p_VEN_SYS` (36 mmHg) is the
  pressure of the lumped systemic venous compartment, not a measured CVP.
- **The history has one sample more than the steps**: the initial state comes first. Take beats
  from the end (`[-n:]`), or drop the first sample before splitting into beats.

`model.print_info()` logs the current volumes, pressures and flows as tables. `model.volumes`
holds the final state's volumes; for the volumes over time pass the history's states:

```python
states = np.array([history[name] for name in Regazzoni2020.state_names()])
total = Regazzoni2020.compute_volumes(model.parameters, states)["Total"]  # one value per output
```
<!-- verified: the blocks above after Regazzoni2020().solve(num_beats=10, dt=1e-3): 136.84 / 66.99 / 69.86 / 0.51 / 5.24 / 119.8 / EDP 16.4 (47.8 at the largest volume) / (118.8, 79.9) / p_RA 7.9; p_VEN_SYS mean 35.9; 8001 outputs for 8000 steps; total 1617.876 at every output -->

## A periodic state

A closed loop moves blood between compartments until it settles. Regazzoni2020's default initial
state is already on its limit cycle (the end-diastolic volume changes by under 0.1 mL from beat 2).
After a parameter change it takes longer: 10–20 beats until the EDV changes by less than 0.1 mL
per beat (halving the LV's `EA`: 12 beats; heart rate 1.5 Hz: 13; pulmonary resistance × 5: 18).
Run enough beats, compare the EDV of the last two, and report the last beat. A `dt/2` run cannot
show a beat that has not settled: both runs share it.
<!-- verified: 40-beat runs, EDV per beat, first beat after which every change < 0.1 mL: defaults 2, HR 1.0 10, HR 1.5 13, HR 2.0 19, LV EA/2 12 (EDV 137.0, 143.4, 145.3, 145.7 at beats 1, 5, 10, 20), PUL R_AR x5 18, SYS R_AR x1.5 4 -->

## The time step

Forward Euler is first order. For the defaults 1 ms is converged to about 0.1 mL (EDV 136.84,
136.80 and 136.75 mL at 1, 0.5 and 0.1 ms; 10 beats take 0.8, 1.6 and 6.3 s). A stiffer parameter
set (higher elastances, smaller compliances or inertances) may need a smaller `dt`; check at
`dt/2`.
<!-- verified: Regazzoni2020 defaults, 10 beats at dt 1, 0.5, 0.1 ms -->

## Files and logging

Each model writes to its `outdir` (`results-regazzoni` for Regazzoni2020, `results` for the
others, relative to the working directory): `parameters.json` and `initial_conditions.json` when
it is built, and `state.txt`, `results_state.txt`, `results_var.txt`, `time.txt`,
`state_names.txt`, `var_names.txt` at the end of `solve` (and during it, see `checkpoint` above). Give every
model its own `outdir` (a `pathlib.Path`; a string raises `AttributeError`), or two runs
overwrite each other's files.

Building a model sets up logging (rich, INFO) and logs its parameters and initial states as
tables from the second model on; `solve` logs each beat. `verbose=True` (or `print_info()`) logs the tables of
volumes, pressures and flows at **every step**: avoid it except for a few steps. To quieten
everything: `logging.getLogger("circulation").setLevel(logging.WARNING)` after building the model.
<!-- verified: files listed after a solve; Regazzoni2020(outdir="out-str") raises AttributeError 'str' object has no attribute 'mkdir'; base.CirculationModel.__init__ calls log.setup_logging (logging.basicConfig) after logging the tables, so the first model built in a process logs no tables; after the setLevel line, solve, print_info and building another model logged nothing (scratch script) -->

## Callbacks

`callback(model, i, t)` is called after every step, with the step number and the time; use it to
record extra quantities or to advance another model. With `num_beats` its `t` lags by one step
per beat (beat `k` starts at `k × (RR - dt)`); compute the time as `i * dt` if it matters.
`reset_callback` is called when a step is retried after a `RuntimeError` raised in the
right-hand side. `callback_save_state(model)` is called whenever the state files are written,
but only models that pass extra keywords on to the base class accept it (`ThreeElementWindkessel`
and Zenker); `Regazzoni2020(callback_save_state=...)` raises `TypeError`.
<!-- verified: callback times for 2 beats at dt 1 ms: (0, 0.0), (799, 0.799), (800, 0.799), (1599, 1.598) -->
