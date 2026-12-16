# WindSight

Code and results of the paper

> A. M. Khan, Z. Cui and B. Jamil, "Seeing the Wind: Vision–Language–Action Planning with Certified Dispatch for
> Urban Delivery Drones," submitted to IEEE Transactions on Intelligent Transportation Systems, 2026.

WindSight adds three parts to a wind-aware route planner for delivery drones:

1. a **belief map** that corrects the forecast wind in the planner's inputs, with the planner's own plan as the fallback;
2. a **re-timing** that slows each route to the flight controller's limits;
3. a **vision–language–action (VLA) model with a certificate** (isotonic calibration and learn-then-test) that
   dispatches a route only if its calibrated failure probability is below the city's threshold.

## Contents

| Path | What |
|---|---|
| `phaseN/` | all code of the study: missions and folds, candidate routes, belief map, combined rule, re-timing, risk models (LightGBM, image classifier, VLA), calibration and certificate, analysis and tables |
| `phaseN/vast/` | the job scripts used on rented GPU/CPU machines (kept as run, for the record) |
| `hil/` | export of routes to the PX4 hardware-in-the-loop rig and comparison of the flights |
| `hil/airsim/replay_3d.py` | draws a logged flight as a 3-D video of the city (display only) |
| `docs/TRAINING_TRUST_PROTOCOL.md` | training, stopping and calibration rules for the learned models |
| `results/readouts/` | summary read-outs (JSON) behind the numbers of the paper |

Release assets (see the Releases page):

| Asset | What |
|---|---|
| `results_per_mission.zip` | per-mission results (CSV) of all compared methods, all cities and splits |
| `les_fields.zip` | the large-eddy simulation (PALM) wind fields used as truth, 17 city–direction cases, with the forecast-grid checks |
| `vla_adapters_<city>.zip` | the fine-tuned VLA adapters (three seeds per held-out city) |

The scripts are published as they were used. Internal names and local paths were replaced by neutral
ones; nothing else was changed.

## Planner

The planner and simulator are the first author's software
[`wind-aware-delivery`](https://github.com/abdul-mannan-khan/wind-aware-delivery). The code here reads it from a
checkout at a fixed commit (`phaseN/wad.py`; set `VLMB_WAD_DIR` and `VLMB_WAD_COMMIT`). The versions used are listed
in Supplement S4 of the paper.

## Running

Python 3.10+, with `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `torch`, `transformers`, `peft`,
`pyyaml`, `matplotlib` and `pillow`. Each module documents its command line at the top of the file, for example

    python -m phaseN.b7_final --city london --split test --les-dir <LES> --qes-dir <QES> --out out/b7/london_test.csv
    python -m phaseN.analysis --help

## Licence

Code: MIT (`LICENSE`). Results, wind fields and adapters: CC BY 4.0. Building geometry of the London and Manhattan
districts: © OpenStreetMap contributors, Open Database Licence.
