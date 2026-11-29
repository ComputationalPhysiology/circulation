# Code generation from the `.ode` file

Regazzoni2020 is also written in gotranx's `.ode` language, `regazzoni2020.ODE_FILE`
(`src/circulation/regazzoni2020.ode`), kept equal to the Python class by the package's tests. With
gotranx (≥ 1.8) it becomes code for other targets: **UFL**, so that a FEniCSx mechanics solver can
put the circuit's equations in its own Newton system; numpy Python; C. More on gotranx in the
gotranx-odes skill.

## The file

- **Components**: `circulation` (the 12 states and their equations), `timing` (`beat_phase =
  Mod(t, RR)`), and one per chamber, `LA`, `LV`, `RA`, `RV`, each computing its pressure from its
  elastance. Subtracting a component (`ode - ode.get_component("LV")`) leaves what it computed as
  a **missing variable**: an argument the generated code expects. That is the seam where an
  external model supplies a chamber pressure.
- **Parameters** are flat: `RR` (beat length, s), `valve_steepness` (200), `Rmin_MV`, `Rmax_MV`, …,
  `R_AR_SYS`, `C_VEN_PUL`, …, `EA_LV`, `EB_LV`, `TC_LV`, `TR_LV`, `V0_LV`, and `tC_eff_LV`,
  `tR_eff_LV` (the contraction and relaxation onsets reduced modulo `RR`), and the six external
  flow keys. `regazzoni2020.flat_ode_parameters(params)` turns the nested parameters of the Python
  class into these 56 values and computes `RR`, `tC_eff_*` and `tR_eff_*`.
- **States** have the class's names (`V_LV`, `p_AR_SYS`, `Q_VEN_PUL`, …).
<!-- verified: gotranx.load_ode(ODE_FILE).components: circulation, timing, LA, LV, RA, RV; len(flat_ode_parameters()) == 56 -->

## UFL, for a 3D solver

UFL has no `Mod`, so the full file does not translate: the generated code writes
`beat_phase = t % RR`, which fails on dolfinx `Constant`s (`TypeError`). Remove `timing` and the
chamber(s) your model replaces, and supply `beat_phase` yourself:

```python
import gotranx
from gotranx.cli import gotran2ufl
from gotranx.codegen.python import Format
from circulation import regazzoni2020

ode = gotranx.load_ode(regazzoni2020.ODE_FILE)
coupled = ode - ode.get_component("timing") - ode.get_component("LV")  # also "RV" for a BiV
code = gotran2ufl.get_code(coupled, format=Format.none)
model = {}
exec(code, model)  # or write `code` to a .py file and import it

missing = sorted(model["missing"], key=model["missing_index"])  # ['beat_phase', 'p_LV']
states = sorted(model["state"], key=model["state_index"])  # never assume the order
flat = regazzoni2020.flat_ode_parameters()  # or flat_ode_parameters(params) after a change
parameters = model["init_parameter_values"](
    **{k: v for k, v in flat.items() if k in model["parameter"]}
)
# model["rhs"](t, states, parameters, missing_variables) returns one UFL expression per state,
# given UFL values (dolfinx Constants or Functions) for t, the states and the missing variables.
```

- **Order states and missing variables through `state_index` and `missing_index`.** gotranx
  orders them its own way (`missing` is `['beat_phase', 'p_LV']` here), not in the order of the
  file.
- **Drop the parameters the subtracted components owned** before `init_parameter_values`: after
  removing `LV`, the seven `*_LV` elastance parameters no longer exist (fenicsx-pulse's
  `GotranxCirculation` drops them for you and lists them in `ignored_parameters`).
- `beat_phase` must be `t mod RR`, in `[0, RR)`, each step (`beat_phase.value = t % RR`).
- The valves are smooth: the code uses `ufl.conditional` and `ufl.atan`, and `valve_steepness`
  sets how sharp the switch is (a Newton solver may like a smaller value; the class has 200
  built in).
- `gotranx ode2ufl` on the command line translates a whole file; to remove components there,
  write a reduced `.ode` file or use the Python route above.
- In a monolithic solve the mechanics problem steps the circuit (fenicsx-pulse:
  `circulation_scheme` `backward_euler` or `bdf2`); you need `rhs` only, not a gotranx scheme.

Check it against the class before trusting it, by evaluating the UFL with dolfinx at a state and
comparing with `Regazzoni2020(p_LV=...).rhs(t, y)`: over 20 random states and times they agree to
2.9e-14 (relative).
<!-- verified: the block above with gotranx 2.10.0 (and the same recipe on gotranx sources 1.8.0 and 2.0.0; 1.7.0 cannot parse the file's inline comments), circulation 0.4.0, dolfinx 0.11: missing ['beat_phase', 'p_LV']; the 7 ignored LV parameters; 28 ufl.conditional and 8 ufl.atan in the code; the full ODE's UFL fails with TypeError "unsupported operand type(s) for %: 'Constant' and 'float'"; the comparison in a scratch script, rhs evaluated with assemble_scalar on a unit interval -->

In fenicsx-pulse all of this is `GotranxCirculation(ode_file=regazzoni2020.ODE_FILE,
parameters=regazzoni2020.flat_ode_parameters(params), drop_components=("timing", "LV"))`; its
CLI takes the same as `ode_file = "circulation:regazzoni2020.ode"` and `drop_components = [...]`
in `[circulation]` ([coupling.md](coupling.md)).

## Python or C, standalone or segregated

The Python and C backends handle `Mod`, so the whole file works there:

```python
import gotranx
from gotranx.cli import gotran2py
from gotranx.schemes import Scheme
from circulation import regazzoni2020

ode = gotranx.load_ode(regazzoni2020.ODE_FILE)
code = gotran2py.get_code(ode, scheme=[Scheme.forward_explicit_euler])
model = {}
exec(code, model)
y = model["init_state_values"]()
p = model["init_parameter_values"](**regazzoni2020.flat_ode_parameters())
dt = 1e-3
for n in range(20 * 800):  # 20 beats of 0.8 s
    y = model["forward_explicit_euler"](y, n * dt, dt, p)
```

This reproduces the class: SV 69.85 mL and EDV 136.84 mL on the 20th beat, as `solve` gives. From
the command line: `gotranx ode2py regazzoni2020.ode --scheme forward_explicit_euler`, `gotranx
ode2c regazzoni2020.ode`. For segregated coupling with a generated circuit, drop the replaced
chamber only (keep `timing`) and pass its pressure as the missing variable; fenicsx-pulse's
`GotranxNumpyCirculation` does this for `SplitCoupling`.
<!-- verified: the block above run for 20 beats: SV 69.85, EDV 136.84 (class: 69.86, 136.84) -->

## After a parameter change

Rebuild the flat parameters from the changed nested ones with `flat_ode_parameters(params)`:
it recomputes `RR` and the onsets `tC_eff_*`, `tR_eff_*`. Setting `RR` alone leaves the onsets
at their values for 0.8 s beats: at 1 Hz the atria then contract at the wrong time, and the
generated model gives SV 77.6 mL where the class gives 83.0 mL (`flat_ode_parameters` gives 83.0).
<!-- verified: generated Python, forward Euler 20 beats at RR 1.0: flat_ode_parameters({HR: 1}) SV 83.04, EDV 149.66; init_parameter_values(RR=1.0) only: SV 77.60, EDV 143.11; Regazzoni2020(HR=1.0).solve(num_beats=20): 83.04, 149.66 -->
