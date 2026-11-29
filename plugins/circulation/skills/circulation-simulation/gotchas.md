# Gotchas

Each entry: what happens, why, what to do instead. The comment under each says what was run
(circulation 0.4.0, gotranx 2.10, dolfinx 0.11, Linux).

## Units on a parameter are not converted

**What happens:** `Regazzoni2020(parameters={"chambers": {"LV": {"EA": 3.0 * ureg("kPa/mL")}}})`
runs with `EA` = 3.0 mmHg/mL, not 22.5.
**Why:** the defaults carry pint units for display, but models strip every quantity to its
magnitude (`base.remove_units`) without converting it to mL, mmHg and s.
**Do instead:** pass bare numbers in mL, mmHg and s; convert with pint yourself first if needed
(`(3.0 * ureg("kPa/mL")).to("mmHg/mL").magnitude`).
<!-- verified: a kPa/mL quantity for EA is stored as 3.0; mixing a bare HR with a quantity EA works, both taken by magnitude -->

## A misspelled parameter is accepted

**What happens:** `parameters={"HRR": 2.0}` or `{"chambers": {"LV": {"EA_typo": 9.0}}}` runs with
the defaults and no warning.
**Why:** the parameters are merged into the defaults key by key; unknown keys are added, then never
read.
**Do instead:** copy keys from `default_parameters()`, and check after construction that the
dictionary has no keys the defaults lack.
<!-- verified: both keys present in model.parameters afterwards, HR still 1.25 -->

## A withdrawal (or any absolute-time event) never happens

**What happens:** a bleed set for 1–6 s, solved with `num_beats=40`, removes no blood.
**Why:** with `num_beats`, `solve` passes the right-hand side the time within each beat (0 to
`RR`), so an event after the first beat's end is never reached. The elastances are periodic and
do not notice. The package's own `examples/regazzoni_bleeding.py` withdraws over 1–2 s with beats
shorter than 1 s, so its Regazzoni2020 run shows only the effect of the changed parameters.
**Do instead:** use `solve(T=...)` for anything that depends on absolute time (withdrawal,
infusion, Zenker, a pressure function of global time).
<!-- verified: 500 mL withdrawal: num_beats=40 -> Total 1617.9 mL, rhs saw t up to 0.799; T=32 -> 1117.9 mL, t up to 31.999 -->

## The whole `.ode` file does not translate to UFL

**What happens:** UFL generated from `regazzoni2020.ODE_FILE` as it is fails when evaluated with
dolfinx values: `TypeError: unsupported operand type(s) for %: 'Constant' and 'float'`.
**Why:** the `timing` component computes `beat_phase = Mod(t, RR)`, and UFL has no modulo.
**Do instead:** subtract `timing` (and the chambers your model replaces) and supply `beat_phase`
= `t % RR` each step ([code-generation.md](code-generation.md)).
<!-- verified: gotran2ufl.get_code on the full ODE, rhs called with dolfinx Constants -->

## The generated model beats at the wrong times after a heart-rate change

**What happens:** generated code with `RR=1.0` set alone gives SV 77.6 mL where the class at 1 Hz
gives 83.0 mL.
**Why:** the `.ode` file's chamber onsets `tC_eff_*`, `tR_eff_*` are reduced modulo `RR` outside
it; they keep their values for 0.8 s beats.
**Do instead:** build the flat parameters with `regazzoni2020.flat_ode_parameters(params)` from
the changed nested parameters.
<!-- verified: generated Python with forward Euler, 20 beats at RR 1.0 -->

## A higher heart rate collapses the stroke volume

**What happens:** `"HR": 2.0` gives SV 10.6 mL, EF 0.18, aortic pressure 34/29 mmHg.
**Why:** the elastance timings (`TC`, `TR`, `tC`) are in seconds; the LV's 0.65 s of contraction
and relaxation overrun a 0.5 s beat.
**Do instead:** scale `TC`, `TR` and `tC` of every chamber by `(1 / HR) / 0.8`, or choose them
from data for that rate ([scenarios.md](scenarios.md)): 44.9 mL and 114/88 mmHg at 2 Hz.
<!-- verified: 40 beats at HR 2.0, timings fixed and scaled -->

## Reporting a beat that has not settled

**What happens:** after a parameter change the first beats differ from the periodic state:
halving the LV's `EA` gives EDV 137.0 mL on beat 1 and 145.7 mL by beat 20.
**Why:** the closed loop redistributes blood over 10–20 beats; only the defaults start on the
limit cycle. A `dt/2` run shares the same transient.
**Do instead:** run 20 or more beats and report one whose EDV changed by less than about 0.1 mL
from the previous ([running.md](running.md)).
<!-- verified: LV EA/2, 40 beats, EDV per beat; settled (all changes < 0.1 mL) from beat 12 -->

## `add_units=True` fails

**What happens:** `Regazzoni2020(add_units=True).solve(num_beats=1)` raises
`DimensionalityError: Cannot convert from '1 / hertz' to 'dimensionless'`.
**Why:** the unit-carrying path does not handle the heart rate's unit.
**Do instead:** leave `add_units` at `False` (the default); check units by hand.
<!-- verified: run as written -->

## Files appear in the working directory

**What happens:** building a model creates `results-regazzoni/` (Regazzoni2020) or `results/`
(the others) where Python runs, and `solve` writes the state files there; two models overwrite
each other. Running the package's tests leaves both in the checkout.
**Why:** `outdir` has a default, and the model writes `parameters.json` when it is built.
**Do instead:** pass `outdir=Path(...)` per model (a `pathlib.Path`; a string raises
`AttributeError`).
<!-- verified: pytest on main left results/ and results-regazzoni/ untracked; Regazzoni2020(outdir="x") raises AttributeError 'str' object has no attribute 'mkdir' -->

## `circulation.bestel` is not there

**What happens:** `import circulation; circulation.bestel` raises `AttributeError`.
**Why:** the package's `__init__` does not import the `bestel` module.
**Do instead:** `from circulation import bestel`.
<!-- verified: run as written -->

## The output times are off

**What happens:** with `dt_eval=0.03` and 0.8 s beats, `history["time"]` steps by 0.0296 s, and
the callback's `t` repeats a value at each beat boundary (beat `k` starts at `k × (RR - dt)`).
**Why:** `solve` spaces the output times with `linspace` over the number of stored points, and
the callback time is computed from the last time of the beat, not the beat length.
**Do instead:** use a `dt_eval` that divides the beat length (or none), and compute time as
`step × dt` in a callback.
<!-- verified: dt_eval 0.03, 2 beats: 55 points, times 0, 0.02963, 0.05926; callback (799, 0.799), (800, 0.799) -->

## Logging floods the output

**What happens:** every model built after the first logs two full tables; `verbose=True` logs
volumes, pressures and flows at every step.
**Why:** each model calls `logging.basicConfig` with a rich handler at INFO.
**Do instead:** `logging.getLogger("circulation").setLevel(logging.WARNING)` after building the
first model; keep `verbose=False`.
<!-- verified: after the setLevel line nothing was logged by solve, print_info or a new model -->

## A 3D coupling with an adaptive integrator is slow

**What happens:** `solve(method="RK45")` with a 3D pressure function runs about 8 times as many
mechanics solves as forward Euler, many at trial states.
**Why:** each right-hand-side evaluation calls the pressure function.
**Do instead:** forward Euler at 1 ms (one call per step) for segregated coupling, or the
monolithic route ([coupling.md](coupling.md)).
<!-- verified: p_LV calls for 2 beats at dt 1 ms: 1601 forward Euler, 12831 RK45 -->

## `examples/lv_coupling_3D0D.py` does not run

**What happens:** the package's 3D-0D example fails before its first solve.
**Why:** it uses names that no longer exist (`bestel.default_parameters`,
`bestel.activation_function`, `Regazzoni2020(p_LV_func=...)`, `update_state`,
`solve(num_cycles=...)`) and is not in the docs.
**Do instead:** start from fenicsx-pulse's `demo/time_dependent/monolithic_3d0d.py`
(monolithic) or `land_circulation_biv.py` (segregated) ([coupling.md](coupling.md)).
<!-- verified: each name checked against src/circulation (bestel has no such functions; Regazzoni2020 takes p_LV; base has update_inital_state; solve takes num_beats); not run, it needs dolfinx and cardiac-geometriesx -->
