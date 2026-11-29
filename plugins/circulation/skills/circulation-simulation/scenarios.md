# Scenarios: parameters, pathologies, calibration

All numbers below are Regazzoni2020's last beat after enough beats to settle (40), at `dt` 1 ms,
against the defaults (LV 120/10 mmHg, aorta 119/80, SV 69.9 mL, EF 0.51, RV peak 25 mmHg).

## Changing parameters

Pass a partial nested dict; it is merged into `default_parameters()`. Bare numbers, in mL, mmHg
and s:

```python
from circulation.regazzoni2020 import Regazzoni2020

model = Regazzoni2020(parameters={"chambers": {"LV": {"EA": 2.241}}})  # half the LV's contractility
```

| Change | Effect (last beat) |
|---|---|
| LV `EA` × 0.5 (contractility) | SV 60.9 mL, EF 0.42, LV 105/12, aorta 105/70 |
| systemic `R_AR` × 1.5 (afterload) | SV 65.0 mL, EF 0.47, aorta 141/103 |
| pulmonary `R_AR` × 5 | SV 53.8 mL, RV peak 32, pulmonary artery 29/27, aorta 94/64 |
<!-- verified: each row a 40-beat run with that one change; values read off the last beat -->

To change one value of the defaults in place, strip the units first and edit the plain dict:

```python
from circulation import base
from circulation.regazzoni2020 import Regazzoni2020

params = base.remove_units(Regazzoni2020.default_parameters())
params["circulation"]["PUL"]["R_AR"] *= 5
model = Regazzoni2020(parameters=params)
```

Read keys from `default_parameters()`: a misspelled key is added to the dictionary and ignored
([gotchas.md](gotchas.md)).

## Heart rate

`"HR"` (Hz) sets the beat length, but the chambers' timings `TC`, `TR` and `tC` are in seconds and
do not follow it. The LV's contraction and relaxation take 0.65 s; at 2 Hz (0.5 s beats) they
overrun the beat and the heart barely ejects. Scale the timings with the beat length unless the
point is to keep them fixed:

```python
from circulation import base
from circulation.regazzoni2020 import Regazzoni2020

HR = 2.0  # Hz
params = base.remove_units(Regazzoni2020.default_parameters())
params["HR"] = HR
for chamber in params["chambers"].values():
    for key in ("TC", "TR", "tC"):
        chamber[key] *= (1 / HR) / 0.8  # the defaults are for 0.8 s beats
model = Regazzoni2020(parameters=params)
```

| HR | timings fixed | timings scaled |
|---|---|---|
| 1.5 Hz | SV 49.5 mL, aorta 99/73, CO 4.5 L/min | SV 64.3 mL, aorta 127/90, CO 5.8 L/min |
| 2.0 Hz | SV 10.6 mL, EF 0.18, aorta 34/29, CO 1.3 L/min | SV 44.9 mL, EF 0.40, aorta 114/88, CO 5.4 L/min |
<!-- verified: the block above, and the same without the loop, 40 beats each -->

The atria contract at `tC` 0.9 s, past the end of the default 0.8 s beat; the elastance wraps it
into the beat, so they contract 0.1 s into it, just before the ventricles' next beat.

## Bleeding and infusion

The six `"external"` keys add a flow to the systemic veins: `flow_withdrawal` (negative, mL/s)
between `start_withdrawal` and `end_withdrawal` (s), `flow_infusion` between `start_infusion` and
`end_infusion`. These are absolute times, so run with `T`, not `num_beats`
([gotchas.md](gotchas.md)):

```python
from circulation.regazzoni2020 import Regazzoni2020

bleed = {
    "circulation": {
        "external": {"start_withdrawal": 1.0, "end_withdrawal": 6.0, "flow_withdrawal": -100.0}
    }
}
model = Regazzoni2020(parameters=bleed)
history = model.solve(T=32.0, dt=1e-3)  # 500 mL out between 1 and 6 s
print(model.volumes["Total"])  # 1118 mL, from 1618
```

Regazzoni2020 has no reflexes: after losing 500 mL its SV falls to 47 mL and the aorta to 81/54
mmHg, and nothing compensates.

**A bleed given as a percentage of blood volume** refers to the whole blood volume (about 70 mL/kg,
some 5 L in an adult), but Regazzoni2020 holds only 1618 mL: the chambers and the vessels'
stressed volume. Withdrawing 15 % of 5 L (750 mL) takes 46 % of the model's volume and gives severe
shock (aorta 61/41 mmHg, CO 2.7 L/min), stronger than in a person, whose veins move unstressed blood
into the circulation. Say which convention you use: the clinical volume in mL (overstates the
effect), the percentage of the model's 1618 mL (understates it), or Zenker, which holds the whole
4825 mL including unstressed volume and has the venous reflex.

For the reflex response (heart rate, resistance, contractility, venous tone over minutes), use
Zenker, whose parameters take the same keys at the top level:

```python
from circulation.zenker import Zenker

rest = Zenker()
rest.solve(T=100.0, dt=1e-3, dt_eval=0.1)
bleeding = Zenker(
    parameters={"start_withdrawal": 10.0, "end_withdrawal": 20.0, "flow_withdrawal": -50.0}
)
history = bleeding.solve(T=200.0, dt=1e-3, dt_eval=0.1, initial_state=rest.state)
```

Heart rate rises from 1.84 to 2.18 Hz and arterial pressure returns from 62 to 67 mmHg. The
package's `examples/regazzoni_bleeding.py` carries Zenker's adapted heart rate, resistance and
contractility over to Regazzoni2020 as factors (its own Regazzoni2020 withdrawal runs with
`num_beats` and never takes effect).
<!-- verified: the Regazzoni2020 block: Total 1117.9 mL; a 750 mL bleed (-75 mL/s, 1-11 s, T = 48 s, scenario run): aorta 61/41, CO 2.71 L/min, settled 13 beats after the bleed, SV 47.3, aorta 81/54 after 32 s; the same parameters with num_beats=40: Total 1617.9, no change. The Zenker blocks (100 s rest, then 200 s): HR 1.84 -> 2.18 Hz, Pa 69.9, 62.1 at 20 s, 66.7 at 200 s, SV 25.0 -> 18.1 mL. The example: its Regazzoni2020 withdrawal window is 1-2 s with beats shorter than 1 s, solved with num_beats=100 -->

## Vena cava occlusion: the end-systolic pressure-volume relation

Lowering the filling (the venous pressure, or the stressed blood volume) beat by beat and fitting
the end-systolic points gives the ESPVR. `examples/regazzoni_vco_experiment.py` does this and
recovers a slope of 4.68 mmHg/mL and an intercept of 42.3 mL against the LV's `EA` 4.48 and `V0`
42: the slope is close to `EA + EB` (4.65), because the elastance at end systole is near its
peak, not `EA` alone.
<!-- verified: the example's printed output in the docs build (CI=1): slope 4.68, V0 42.29, R² 1.0000, EA 4.48 -->

## Calibrating to targets

Pressures and volumes emerge from the whole loop, so calibration means an optimisation over a few
parameters. The pattern of the package's `examples/optimize_healthy_baseline.py` and
`examples/optimize_pulmonary_hypertension.py`:

- choose targets (systolic/diastolic and end-diastolic pressures, SV, EF, RV pressures) and a
  handful of parameters that move them (`EA`, `EB`, `R_AR`, `C_AR`, `C_VEN`), with bounds;
- scale every parameter to about 1 for the optimiser;
- control preload through the blood volume, not by "setting" an end-diastolic pressure: the
  examples add a `TOTAL_VOLUME_OFFSET` as a change in initial venous pressure
  (`offset / C_VEN`);
- each cost evaluation runs 10 beats at `dt` 2 ms (about 0.4 s), measures the last beat, and
  returns a weighted sum of squared relative errors;
- `scipy.optimize.minimize(..., method="Nelder-Mead")` with bounds.

Expect hundreds of evaluations: minutes for a few parameters, much more for many. The examples stop
at 20 optimizer iterations when the environment variable `CI` is set (in the docs build), where
the pulmonary hypertension fit reaches RV 44/9 mmHg against a target of 60/10: stopped early, not
converged. (Their printed `Iter` counter counts cost evaluations, not optimizer iterations.) Report the final cost and which targets are met, and run the calibrated parameters for
enough beats to check the result is periodic.
<!-- verified: both examples read; their printed output from the docs build with CI=1 (healthy baseline final cost 0.83; PH RV 44/9 mmHg at the last printed line, `Iter 30` = cost evaluation 30 within maxiter 20, target 60/10, "Maximum number of iterations has been exceeded") -->

## Other models' parameters

- ThreeElementWindkessel: preload `P_venous`, afterload `R_c`, `R_p`, `C`, valve resistances
  `R_mitral`, `R_aortic`, and `chambers.LV` as above. Flat except `chambers`.
- Zenker: flat; the reflex ranges (`f_HR_min`/`f_HR_max`, `R_TPR_min`/`R_TPR_max`,
  `C_PRSW_min`/`C_PRSW_max`, `Vv0_min`/`Vv0_max`), `Pa_set`, `tau_Baro`, and the six external-flow
  keys.
