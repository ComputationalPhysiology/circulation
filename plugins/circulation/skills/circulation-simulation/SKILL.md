---
name: circulation-simulation
description: Set up, run, calibrate and couple lumped-parameter (0D) models of the blood circulation with the circulation package. Covers the closed-loop four-chamber Regazzoni2020 model, the left-ventricle three-element Windkessel, the beat-averaged Zenker model with a baroreflex, and the Bestel activation and pressure models; pressure-volume loops and haemodynamic metrics; pathologies (bleeding, pulmonary hypertension, changed contractility or resistance) and calibration to clinical targets; and coupling to a 3D mechanics model, either segregated (a chamber pressure from the user's own code) or monolithic through the model's gotranx .ode file translated to UFL (fenicsx-pulse, simcardemsx). Use when the user wants PV loops, a closed-loop circulation, a Windkessel afterload, a 0D boundary condition for a 3D heart, or UFL/Python/C code generated from the circulation model.
---

# 0D circulation models with circulation

circulation models the blood circulation as a **lumped-parameter (0D) circuit**: compartments
(heart chambers, arteries, veins) with a volume or a pressure each, joined by resistances,
compliances, inertances and valves, written as a system of ODEs in time. The heart chambers'
pressures come from a **time-varying elastance** (`p = E(t) (V - V0)`) unless the user supplies
them, which is how a 3D mechanics model replaces a chamber. Units are mL, mmHg and s throughout.
Docs: https://computationalphysiology.github.io/circulation, source
https://github.com/ComputationalPhysiology/circulation.

```python
from circulation.regazzoni2020 import Regazzoni2020

model = Regazzoni2020()  # writes its parameters to ./results-regazzoni
history = model.solve(num_beats=10, dt=1e-3)  # forward Euler, 1 ms steps
V, p = (
    history["V_LV"][-800:],
    history["p_LV"][-800:],
)  # the last beat (0.8 s at 75 bpm): the PV loop
```

Your job: find out what the user wants to simulate, agree on the model, the parameters and (for
3D coupling) the route, build the simulation as a script, and check it before handing it over.
Work through the five steps below in order. Ask **one question at a time** (use your agent's
question tool if it has one, otherwise ask in plain text).

Reference files (read when a step needs them):

- [install.md](install.md) — installing circulation and the optional pieces
- [models.md](models.md) — the models, their states, parameters, defaults and cost
- [running.md](running.md) — `solve`, the history, PV-loop metrics, reaching a periodic state,
  output files and logging
- [scenarios.md](scenarios.md) — changing parameters, heart rate, pathologies, bleeding and
  infusion, vena cava occlusion, calibration to targets
- [coupling.md](coupling.md) — replacing a chamber with your own pressure, segregated and
  monolithic 3D-0D coupling, blood volume and units
- [code-generation.md](code-generation.md) — the `.ode` file, generating UFL (for a 3D solver),
  Python or C code with gotranx, which components to remove
- [gotchas.md](gotchas.md) — things that go wrong silently, and what to do instead

## Step 1: Check the environment

```bash
python -c "import circulation, circulation.regazzoni2020 as r; print(circulation.__file__, r.ODE_FILE.is_file())"
```

- **Version.** This skill describes circulation 0.4. What counts is that the command works:
  `regazzoni2020.ODE_FILE` and `flat_ode_parameters` (the `.ode` route) are in 0.4, not in 0.3.
  If the import fails, see [install.md](install.md).
- Later, check only what the plan needs: scipy for `method=` other than forward Euler and for
  calibration, matplotlib for figures, gotranx ≥ 1.8 for code generated from the `.ode` file
  (`python -c "import gotranx; print(gotranx.__version__)"`), and dolfinx with fenicsx-pulse or
  simcardemsx for 3D coupling (`python -c "import dolfinx, pulse"`, normally in a container).
- **Never install anything without asking.** Show the command and let the user run or approve it.

## Step 2: Interview the user

Ask one question at a time, multiple choice with an "other" option, and say why it matters when
that is not obvious. Skip a topic the user already answered (confirm instead), and one whose answer
would not change what you propose. Topics, in order:

1. **Goal** — a healthy baseline and its PV loop; a pathology or intervention (changed
   contractility, resistance or compliance, pulmonary hypertension, bleeding or infusion, heart
   rate); an experiment such as a vena cava occlusion; calibration to measured targets; or a 0D
   circulation as the boundary condition of a 3D (or other) heart model. For an intervention, also
   its size, rate and duration, and how long to follow it (for a bleed given as a percentage of
   blood volume, which volume it refers to: [scenarios.md](scenarios.md)).
2. **Which chambers are 0D** — all four (closed loop), the left ventricle only against an
   afterload, or some replaced by the user's model (LV, RV or both). For a 3D model: which
   cavities the mesh has.
3. **Time scale** — a few beats to a periodic state, or minutes with a baroreflex (heart rate and
   resistance adapting to blood loss, the Zenker model).
4. **Targets** — pressures (systolic/diastolic, end-diastolic), volumes, stroke volume, ejection
   fraction, cardiac output, heart rate; with units and where they come from.
5. **For 3D coupling only: the route and the solver** — fenicsx-pulse or simcardemsx; segregated
   (the circuit calls the user's pressure function each step) or monolithic (the circuit's states
   join the mechanics' Newton solve, through UFL generated from the `.ode` file). See
   [coupling.md](coupling.md).

## Step 3: Propose alternatives

Present **2–3 approaches with trade-offs and a recommendation**. Typical axes:

- **The model** ([models.md](models.md)): Regazzoni2020 (closed loop, four chambers, valves,
  systemic and pulmonary circulation; 12 states; 10 beats in about 1 s) for anything that needs
  blood volume conservation, both ventricles or filling pressures that respond; the
  ThreeElementWindkessel (LV against a three-element afterload with a fixed venous pressure; 2
  states) for a simple LV afterload; Zenker (beat-averaged, baroreflex; minutes in seconds) for
  haemorrhage and reflex control, but no PV loop; Bestel for a prescribed activation or pressure
  curve over one beat.
- **Chamber pressure**: the built-in time-varying elastance (fast, calibrated defaults) vs the
  user's own function of volume and time (`p_LV`, `p_RV`, `p_BiV`), which is what a 3D model or an
  own 0D ventricle plugs into.
- **3D coupling** ([coupling.md](coupling.md), [code-generation.md](code-generation.md)):
  monolithic in fenicsx-pulse (the circuit's states are unknowns of the mechanics problem; UFL
  generated from `regazzoni2020.ODE_FILE`; one Newton solve per step, the coupling in the
  Jacobian; recommended for fenicsx-pulse) vs segregated (the Python model calls your pressure
  function, one 3D solve per step with forward Euler, no derivatives needed, explicit in the
  coupling) vs simcardemsx (electrophysiology, contraction and mechanics with the circuit).
- **Time stepping** ([running.md](running.md)): the built-in forward Euler at 1 ms (fast, converged
  for the defaults: 0.1 mL between 1 and 0.1 ms) vs `method=` a scipy integrator (adaptive, about
  8 times as many right-hand-side calls, so expensive with a 3D pressure function).
- **Calibration** ([scenarios.md](scenarios.md)): change a few parameters by hand from the
  physiology vs a scipy optimisation over scaled parameters (the package's two calibration
  examples; minutes to hours).

Then **summarise the plan** in a few lines (model, which parameters change and why, initial state,
heart rate, `dt`, number of beats, what is recorded, run time) and get an explicit yes before
writing code.

## Step 4: Build it

Write a script (not a notebook unless asked) that the user can rerun:

```python
import numpy as np
from circulation.regazzoni2020 import Regazzoni2020

dt = 1e-3  # s
model = Regazzoni2020(parameters={"chambers": {"LV": {"EA": 3.0}}})  # mmHg/mL, bare numbers
history = model.solve(num_beats=20, dt=dt)
n = int(round(1 / model.HR / dt))  # steps per beat
V, p = np.asarray(history["V_LV"][-n:]), np.asarray(history["p_LV"][-n:])
print(
    f"SV {V.max() - V.min():.1f} mL, EF {(V.max() - V.min()) / V.max():.2f}, p_LV max {p.max():.0f} mmHg"
)
```

- Give parameters as **bare numbers in mL, mmHg and s**, in the nested layout of
  `default_parameters()` (a partial dict is merged into it). A pint quantity in other units is not
  converted: its number is taken as if it were in mmHg, mL, s ([gotchas.md](gotchas.md)).
- Copy keys from `default_parameters()`: a misspelled key is added without a word.
- Use `num_beats` for periodic runs, and `T` (seconds) for anything that happens at an absolute
  time, such as a withdrawal window: with `num_beats` the model sees the time within each beat
  only ([gotchas.md](gotchas.md)).
- Choose `dt_eval` (output spacing) to divide the beat length, or leave it out.
- Pass `outdir=` to keep the files a model writes out of the working directory.
- For a 3D model, follow [coupling.md](coupling.md) and [code-generation.md](code-generation.md);
  start from a fenicsx-pulse demo rather than from scratch.

## Step 5: Check, then hand over

1. **It is periodic.** Compare the end-diastolic volume of the last two beats; report a beat whose
   EDV changed by less than about 0.1 mL. The defaults start on the limit cycle; a changed
   parameter takes 10–20 beats ([running.md](running.md)).
2. **The numbers are physiological.** Reference: Regazzoni2020's defaults give EDV 137 mL, ESV
   67 mL, SV 70 mL, EF 0.51, LV peak 120 mmHg, end-diastolic pressure 16 mmHg, aortic pressure
   119/80 mmHg, RV peak 25 mmHg, mean right atrial pressure 8 mmHg, cardiac output 5.2 L/min at
   75 bpm ([running.md](running.md) defines each). Compare with the user's targets and say which
   are off.
3. **The blood volume is conserved** (closed loop): `model.volumes["Total"]` stays at its initial
   value (1618 mL for the defaults: the chambers plus the vessels' stressed volume) unless blood
   is withdrawn or infused.
4. **The time step.** Run once more at `dt/2` and compare SV and peak pressures; forward Euler is
   first order, so the error is about the change.
5. **For 3D coupling**: the chamber volume and the cavity volume agree at every step, the pressure
   stays positive, and after the start-up beats the valves open and close once per beat. A loop
   far from the reference values with a working coupling usually means a mesh that is not
   prestressed or calibrated ([coupling.md](coupling.md)).

Hand over: the script, how to run it, the PV loop and metrics against the targets, what was
checked, and what remains uncertain (parameters not calibrated, a model that is not periodic yet).

## Related skills

- **gotranx-odes** — generating code (UFL, Python, C) from the `.ode` file; otherwise see
  https://finsberg.github.io/gotranx.
- **pulse-simulation** — 3D cardiac mechanics with fenicsx-pulse, including its monolithic and
  segregated circulation coupling; otherwise see
  https://finsberg.github.io/fenicsx-pulse.
- **simcardemsx-simulation** — electromechanics with a circulation; otherwise see
  https://computationalphysiology.github.io/simcardemsx.
- **zero-mech-simulation** — 0D mechanics of a ventricle whose pressure can drive this circuit;
  otherwise see https://computationalphysiology.github.io/zero-mech.
- **crossbridge-models** — active tension from calcium, for a mechanics model coupled to the
  circuit; otherwise see https://computationalphysiology.github.io/crossbridge.

Use a related skill if it is available; if not, follow the link.

## Throughout

- **Never install without asking.**
- **State the units at every boundary**: mL, mmHg and s here; SI (m³, Pa) in fenicsx-pulse.
- **Say which parameters you changed** from the defaults, and why.
- Top pitfalls (all in [gotchas.md](gotchas.md)): units not converted; misspelled keys accepted;
  `num_beats` hiding absolute-time events; the whole `.ode` file not translating to UFL; a heart
  rate changed without the elastance timings; files written to the working directory.
