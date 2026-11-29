# The models

Every circuit model is a subclass of `circulation.base.CirculationModel` with the same interface:
`Model(parameters=None, outdir=..., callback=None, initial_state=None, ...)`, `default_parameters()`,
`default_initial_conditions()`, `state_names()`, `var_names()`, `solve(...)`, `rhs(t, y)`,
`history`, `print_info()`. The Bestel models are different: right-hand-side functions for
`scipy.integrate.solve_ivp`.

| Model | What it is | States | Time scale | Cost | Defaults give |
|---|---|---|---|---|---|
| `Regazzoni2020` | closed loop: four chambers (time-varying elastance), four valves, systemic and pulmonary arteries and veins (RLC) | 12 | beats | 10 beats in 0.8 s | LV 120/10 mmHg, aorta 119/80, SV 70 mL, EF 0.51, RV peak 25 |
| `ThreeElementWindkessel` | the LV (time-varying elastance) filling from a fixed venous pressure and ejecting into a three-element Windkessel | 2 | beats | 10 beats in 0.2 s | LV peak 114 mmHg, SV 60 mL, EF 0.53 |
| `Zenker` | beat-averaged: end-systolic and end-diastolic volumes, arterial and venous volumes, a baroreflex state setting heart rate, resistance, contractility and venous tone | 5 | minutes | 60 s in 0.6 s | heart rate 1.84 Hz, arterial pressure 70 mmHg, SV 25 mL |
| `bestel.BestelActivation` | prescribed active stress over one beat | 1 | one beat | — | peak 118 kPa at 0.48 s (in Pa) |
| `bestel.BestelPressure` | prescribed cavity pressure over one beat | 1 | one beat | — | peak 16.1 kPa (120 mmHg) at 0.48 s (in Pa) |
<!-- verified: each model solved with its defaults (forward Euler, dt 1 ms, 10 beats or T as stated) and the numbers read off the last beat; Bestel solved with solve_ivp(Radau) on [0, 1] s with t_eval every 1 ms; timings on Linux/aarch64, circulation 0.4.0 -->

## Regazzoni2020

Regazzoni et al. (2022, arXiv 2020) closed-loop circulation. States (`state_names()`): `V_LA`,
`V_LV`, `V_RA`, `V_RV` (mL), `p_AR_SYS`, `p_VEN_SYS`, `p_AR_PUL`, `p_VEN_PUL` (mmHg), `Q_AR_SYS`,
`Q_VEN_SYS`, `Q_AR_PUL`, `Q_VEN_PUL` (mL/s). Computed each step (`var_names()`): the chamber
pressures `p_LA`, `p_LV`, `p_RA`, `p_RV`, the valve flows `Q_MV`, `Q_AV`, `Q_TV`, `Q_PV`, and the
external flow `I_ext`.

Parameters (`Regazzoni2020.default_parameters()`, nested):

- `"HR"` — heart rate, Hz (1.25, 75 bpm).
- `"chambers"` → `"LA"`, `"LV"`, `"RA"`, `"RV"` → `"EA"` (active elastance amplitude, mmHg/mL),
  `"EB"` (passive elastance), `"TC"` and `"TR"` (contraction and relaxation durations, s), `"tC"`
  (contraction onset within the beat, s), `"V0"` (unstressed volume, mL). The elastance is
  `E(t) = EA·f(t) + EB` with `f` a raised cosine rising over `TC` and falling over `TR`
  (`time_varying_elastance.blanco_ventricle`).
- `"valves"` → `"MV"`, `"AV"`, `"TV"`, `"PV"` → `"Rmin"`, `"Rmax"` (open and closed resistance,
  mmHg·s/mL); a smooth switch between them on the pressure difference.
- `"circulation"` → `"SYS"`, `"PUL"` → `"R_AR"`, `"R_VEN"` (mmHg·s/mL), `"C_AR"`, `"C_VEN"`
  (mL/mmHg), `"L_AR"`, `"L_VEN"` (mmHg·s²/mL); and `"external"` → `"start_withdrawal"`,
  `"end_withdrawal"`, `"start_infusion"`, `"end_infusion"` (s), `"flow_withdrawal"`,
  `"flow_infusion"` (mL/s; a withdrawal is a negative flow), entering the systemic veins.

Chamber pressures can come from the user instead (`p_LV`, `p_RV`, `p_BiV`;
[coupling.md](coupling.md)). The same model is described in gotranx's `.ode` language,
`regazzoni2020.ODE_FILE`, for code generation ([code-generation.md](code-generation.md)).
`model.volumes` gives each compartment's volume (`C × p` for the vessels), `"Heart"`, `"SYS"`,
`"PUL"` and `"Total"`, 1618 mL for the defaults: the chambers' whole volumes (including their
`V0`, 66 mL in all) and the vessels' stressed volumes only. The vessels' unstressed volume, most
of a real circulation's blood (about 5 L in an adult), is not modelled.
<!-- verified: default_parameters(), state_names(), var_names() and compute_volumes read in src/circulation/regazzoni2020.py and printed; Regazzoni2020().volumes["Total"] = 1618.0; the chambers' V0 sum to 66 mL -->

## ThreeElementWindkessel

One ventricle and an open loop: the LV fills from `"P_venous"` (mmHg, 8) through `"R_mitral"`
and ejects through `"R_aortic"` into a characteristic resistance `"R_c"`, a compliance `"C"` and a
peripheral resistance `"R_p"` draining to 0 mmHg. Valves are ideal diodes. States `V_LV`, `p_c`;
variables `p_LV`, `p_ao`, `Q_in`, `Q_out`, `Q_p`. The LV is `"chambers"` → `"LV"` with the same
elastance keys as Regazzoni2020, or the user's `p_LV_func(V, t)`. Preload is a parameter, so
filling does not respond to what the heart ejects: `P_venous` 6 and 12 mmHg give SV 45 and 90 mL.
<!-- verified: P_venous 6.0 / 12.0, 10 beats: SV 44.8 / 89.6 mL, EDV 88.4 / 161.7 mL -->

## Zenker

Zenker, Rubin & Clermont (2007): one ventricle described beat by beat, not within the beat. States
`V_ES`, `V_ED`, `S` (baroreflex activity, 0–1), `Va`, `Vv` (mL, including unstressed volume,
4825 mL in total); variables `fHR` (Hz), `R_TPR`, `C_PRSW`, `Vv0`, `TotalVolume`, `Pa`, `Pcvp`,
`IC`, `ICO`, `I_ext`. The baroreflex (`tau_Baro` 20 s) moves heart rate, resistance, contractility
and venous tone between their `_min` and `_max` parameters to hold arterial pressure near
`Pa_set`. Parameters are flat (no nesting), including the same six withdrawal/infusion keys.
There is no pressure-volume loop: use it for minutes-long responses, or to set Regazzoni2020's
parameters after a bleed (the package's `examples/regazzoni_bleeding.py`).
<!-- verified: read in src/circulation/zenker.py; a 500 mL withdrawal from rest (50 mL/s, 10-20 s, T = 200 s, 1.6 s to run): heart rate 1.84 -> 2.18 Hz, Pa 69.9 -> 62.1 at 20 s -> 66.7 mmHg, SV 25.0 -> 18.1 mL -->

## Bestel

`from circulation import bestel` (not exported by `import circulation` alone). `BestelActivation`
and `BestelPressure` are callables `f(t, y)` for `solve_ivp` over one beat (`t` in s from the
start of the beat; nothing repeats), returning an active stress or a cavity pressure in **Pa**.
`BestelPressure.default_lv_parameters()` and `default_rv_parameters()` are a biventricular pair.
They prescribe a curve; they are not a circuit, but give a 3D model an activation or a pressure
to be driven by. Use a stiff method (`"Radau"`), as the package's example does.
<!-- verified: `import circulation; circulation.bestel` raises AttributeError; examples/bestel.py's solve_ivp(..., method="Radau") reproduced above -->

## Choosing

- PV loops, filling pressures, both ventricles, volume shifts, a 3D heart in a closed loop:
  Regazzoni2020.
- A fixed afterload for one ventricle, a quick check of an LV model's ejection: the Windkessel.
- Reflex responses over minutes (haemorrhage, infusion): Zenker.
- A driving curve for a 3D model with no circuit: Bestel.
