# Coupling a chamber to your own model

A circuit chamber's pressure normally comes from its time-varying elastance. Replace it with your
own model — a 3D mechanics solve, a 0D ventricle — and the circuit gives that model a volume and
takes back a pressure. Two arrangements:

- **Segregated**: the circuit's Python model calls your pressure function each step. Simple, no
  derivatives needed, explicit in the coupling (the pressure comes from the volume at the start
  of the step).
- **Monolithic**: the circuit's states become unknowns of your model's Newton solve, with the
  coupling in the Jacobian. Needs the circuit as UFL, generated from the `.ode` file
  ([code-generation.md](code-generation.md)). This is what fenicsx-pulse's monolithic coupling
  does.

## Units at the boundary

| Quantity | circulation | fenicsx-pulse |
|---|---|---|
| volume | mL | m³ (`pulse.circulation.mL` = 1e-6) |
| pressure | mmHg | Pa (`pulse.circulation.mmHg` = 133.322...) |
| time | s | s |

`circulation.units.mmHg_to_kPa` and `kPa_to_mmHg` convert pressures. Nothing checks the units of
a number handed across: convert once, in named lines.

## Segregated: your own pressure function

`Regazzoni2020(p_LV=..., p_RV=..., p_BiV=...)` replaces the LV's, the RV's or both ventricles'
elastance. `p_LV(V_LV, t)` and `p_RV(V_RV, t)` return a pressure in mmHg; `p_BiV(V_LV, V_RV, t)`
returns both, for a model in which the ventricles interact (a biventricular mesh). The atria keep
their elastances. The ThreeElementWindkessel takes `p_LV_func(V, t)`. A 0D example, an LV with an
exponential end-diastolic relation:

```python
import numpy as np
from pathlib import Path
from circulation.regazzoni2020 import Regazzoni2020
from circulation.time_varying_elastance import blanco_ventricle

activation = blanco_ventricle(EA=1.0, EB=0.0, tC=0.1, TC=0.25, TR=0.4, RR=0.8)  # 0 to 1


def p_LV(V, t):  # mL, s -> mmHg
    passive = 0.5 * (np.exp(0.03 * (V - 42.0)) - 1.0)
    active = 4.5 * activation(t) * (V - 42.0)
    return passive + active


model = Regazzoni2020(p_LV=p_LV, outdir=Path("results-own-lv"))
history = model.solve(num_beats=20, dt=1e-3)
```

How `solve` calls it:

- once per step with forward Euler (800 times a beat at 1 ms, plus once at the start), and about 8
  times as often with an adaptive scipy `method`, at trial states. With a 3D model each call is a
  mechanics solve: keep forward Euler.
- with the time within the beat under `num_beats` (`t` restarts at 0 each beat), the global time
  under `T`.
- a `RuntimeError` raised inside it makes `solve` retry the step at half the step size, up to
  `max_failures` times (calling `reset_callback` first) — but the retried step then covers only
  part of `dt`, so treat a retry as a warning, not a fix.
<!-- verified: the block above, last of 20 beats: SV 83.8 mL, EDV 156.4, EF 0.54, LV 143/4.1 mmHg, aorta 142/95, closed-valve flows down to -1.4e-3 (Q_AV) and -1.8e-3 mL/s (Q_MV); p_LV call counts for 2 beats: 1601 with forward Euler, 12831 with RK45; time seen: max 0.799 with num_beats=2; the retry logic read in base.solve (dti halved, ti = t - dti, one sub-step) -->

### With a 3D model

A 3D chamber cannot return a pressure for a volume without a solve that prescribes the cavity
volume and returns the pressure as a Lagrange multiplier (fenicsx-pulse does this with
`pulse.problem.Cavity`). Rather than `solve`, write the time loop yourself, as fenicsx-pulse's
`demo/time_dependent/land_circulation_biv.py` does: at each step, one `circ.rhs(t, y)` call (which
calls `p_BiV` once, so one 3D solve at the current volumes and time), then a forward Euler update
`y = y + dt * dy`. The 3D model only sees known volumes, so no iteration between the two is
needed. fenicsx-pulse packages the same sequence as `pulse.coupling.SplitCoupling`, fed by the
generated numpy circuit ([code-generation.md](code-generation.md)); its CLI template
`split_biv` sets it up from a TOML file.

## Monolithic

The circuit's right-hand side, generated as UFL from `regazzoni2020.ODE_FILE` with the replaced
chamber and the `timing` component removed, joins the mechanics residual. Each chamber's volume
state is tied to the deformed cavity volume and its pressure is the cavity's Lagrange multiplier;
`beat_phase` (`t mod RR`) is supplied each step. In fenicsx-pulse (see its
`demo/time_dependent/monolithic_3d0d.py`, `monolithic_3d0d_biv.py`, and the CLI templates
`monolithic_lv`, `monolithic_biv`):

```python
import dolfinx
from circulation import base, regazzoni2020
from pulse.circulation import ChamberCoupling, GotranxCirculation

RR = 1.0  # s: the beat length of the 3D model's activation (the demo's Bestel curve is 1 s)
params = base.remove_units(regazzoni2020.Regazzoni2020.default_parameters()) | {"HR": 1.0 / RR}
# (scale the chambers' TC, TR, tC with RR too if the atria should keep their timing: scenarios.md)
circulation_model = GotranxCirculation(
    ode_file=regazzoni2020.ODE_FILE,
    parameters=regazzoni2020.flat_ode_parameters(params),  # after any change to params
    drop_components=("timing", "LV"),
)
beat_phase = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))
# In the fenicsx-pulse problem (mesh in metres: parameters={"mesh_unit": "m", ...}):
#   circulation=circulation_model,
#   chambers=[ChamberCoupling(marker="ENDO", volume_state="V_LV", pressure_missing="p_LV")],
#   circulation_missing={"beat_phase": beat_phase},
# Before the first step:
#   problem.circulation_dt.value = dt  # pulse's default is 1.0 s
#   for name, state, old in zip(circulation_model.state_names, problem.circulation_states,
#                               problem.circulation_states_old):
#       state.x.array[:] = old.x.array[:] = initial[name]  # V_LV = the cavity's volume in mL
# Each step:
#   problem.circulation_time.value = t; beat_phase.value = t % RR
#   if not problem.solve(): raise RuntimeError(...)  # a failed solve returns False, only logs
```

What else the 3D side needs, which belongs to fenicsx-pulse (see the pulse-simulation skill):

- **Mesh units.** The circuit's coupling rows are in SI (m³, Pa), so the problem needs
  `mesh_unit` `"m"`. `cardiac_geometries.mesh.lv_ellipsoid`'s default radii are on a centimetre
  scale; scale the mesh, or give the dimensions in metres as `monolithic_3d0d.py` does.
- **The initial circuit state**, set as above (or with `circulation_model.initial_states_with(
  {"V_LV": ...})`); otherwise the `.ode` defaults are used and `V_LV` does not match the cavity.
- **An activation** for the wall (the demo uses `bestel.BestelActivation`, scaled; crossbridge
  for a model driven by calcium).
- **Prestress and calibration.** `monolithic_3d0d.py` unloads the mesh and calibrates the
  activation so that the 3D LV meets the circuit at physiological volumes. Without them the
  coupling works but the loop is not physiological: on an uncalibrated coarse ellipsoid the LV
  filled from its 150 mL cavity to an EDV of 230 mL, SV 135 mL, aorta 153/78 mmHg.

The circuit is stepped by the mechanics problem (`circulation_scheme`: `"backward_euler"`, or
`"bdf2"`, second order for the same cost), not by circulation's `solve`. Checks without a
circulation model object:

- **Blood volume**: `Regazzoni2020.compute_volumes(params, states)["Total"]` on the recorded
  circuit states (the replaced chamber's volume state is still there).
- **Valve flows**: the UFL model has no monitored values; evaluate
  `GotranxNumpyCirculation(ode_file=regazzoni2020.ODE_FILE, parameters=..., drop_components=("LV",)).monitor(t, states, missing)`
  on the recorded states, or list them in the CLI's `record`.
- **The first beat is a start-up transient**: the mesh's cavity fills from its unloaded volume and
  the valves do not yet open once per beat. Run several beats.

Cost: on a coarse LV ellipsoid (716 cells, P2/P1 incompressible Holzapfel–Ogden), one 1 s beat in
serial took 126 s at `dt` 2 ms (500 steps, 1–5 Newton iterations each) and 224 s at 1 ms; the two
agreed to 0.2 mL and 0.1 mmHg.
<!-- verified: GotranxCirculation's fields and ChamberCoupling read in fenicsx-pulse 0.10 src/pulse/circulation.py; circulation_dt = Constant(mesh, 1.0) and the mesh_unit check in src/pulse/problem.py; the setup and step lines in demo/time_dependent/monolithic_3d0d.py (0ac7b20). A scenario run (a fresh agent with this skill, a trimmed monolithic_3d0d.py without prestress or calibration, psize_ref 0.03, Bestel activation, HR 1 Hz): one beat, no Newton failures, |V_cavity - V_LV| / V_LV <= 4.5e-9, blood volume constant to 1e-4 mL (1649.13: the defaults plus V_LV set to the cavity), EDV 230.0, ESV 94.7, aorta 153/78, timings as stated -->

## simcardemsx

simcardemsx couples electrophysiology, contraction and mechanics to the same circuit (it takes
`beat_phase` together with the beat `period`). See the simcardemsx-simulation skill.

## Blood volume and the initial state

The defaults suit Regazzoni2020's own 0D ventricles. A 3D chamber holds a different volume at a
given pressure, and the closed loop conserves blood (1618 mL of stressed volume by default), so:

- start the replaced chamber's volume state at the mesh's cavity volume (its unloaded or
  end-diastolic volume);
- take blood out elsewhere if the mesh is stiffer or smaller than the 0D chamber, or the filling
  pressures climb (fenicsx-pulse's `land_circulation_biv.py` starts the atria, veins and pulmonary
  arteries at 60 % of their defaults, 570 mL less in total); a softer or larger mesh instead
  over-fills (EDV 230 mL above), which calls for calibrating the mesh, not only moving blood;
- run several beats and judge the last: the first beats move blood between compartments.

Check after every run: the chamber's volume state against the measured cavity volume, positive
pressures, and the valves opening and closing once per beat (`Q_AV`, `Q_MV` large only in
ejection and filling, and near zero otherwise: a closed valve leaks about 1e-3 mL/s through its
`Rmax`).
<!-- verified: the 60 % / 570 mL figures from the comments in fenicsx-pulse demo/time_dependent/land_circulation_biv.py (read, not run); Total 1618 mL measured -->
