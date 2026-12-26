# Tracker control for agrivoltaics under a yield floor

Code, data pipeline and manuscript of a study prepared for *Smart Agricultural Technology* (see `SUBMISSION.md` for the history).

A differentiable simulator (solar geometry, single-axis trackers with backtracking, PV output, light at the crop, soil water, SIMPLE crop model with a shade penalty around flowering) is used to train a neural controller (SALS, simulation-trained adaptive light sharing) that decides every day how much light the modules leave to the crop. It is compared with standard tracking, written rules and optimised schedules. The array density of a site is chosen from its 2001-2014 seasons so that the mean yield stays at 90 % of the open field, and results are for the years 2015-2019 of 222 crop-site pairs held out in three spatial splits (400 pairs in total; wheat, rice, maize, soybean, potato).

Main result: sharing light according to crop phenology raises the land-equivalent ratio from 1.10 to 1.26, optimised schedules reach 1.30-1.31, and a window with two dates per crop reaches the same land-equivalent ratio as the neural controller. A replication on the seasons 2020-2024 with a protocol fixed in advance gave the same result.

## Layout

| path | content |
|------|---------|
| `src/select_sites.py`, `src/download_weather.py`, `src/data.py` | cropland sites and calendars, NASA POWER weather, season tensors |
| `src/physics.py`, `src/simulate.py` | trackers, PV, light, soil water and crop model; differentiable daily rollout |
| `src/sals.py`, `src/run_train.py` | controller, rules, training |
| `src/tune_phenology.py`, `src/tune_budget.py`, `src/tune_cumulative.py`, `src/tune_ramp.py`, `src/tune_crop_window.py` | tuned window, light-budget rule (daily, with memory), CMA-ES schedule, crop-specific window |
| `src/shade_ml*.py`, `src/calibrate_gradient.py`, `src/ensemble_spread.py` | shade response from the meta-analysis in `data/laub/`; ensembles E2 and E3 |
| `src/components.py`, `src/pooled.py` | one rollout per controller and density, from which every shade response is computed; common evaluation protocol |
| `src/analysis_main.py` | main comparison, contrasts, equivalence tests, groups, severity of the misses |
| `REPLICATION_PROTOCOL_2020_2024.md`, `src/recent_seasons.py`, `src/analysis_replication.py` | protocol, weather and analysis of the replication on the seasons 2020-2024 with everything frozen |
| `src/analysis_response.py` | ranking under other responses (density designed again, frozen, or one array for both; four equivalence margins; trade-off on one array), design margins, conformal calibration, design network |
| `src/analysis_secondary.py`, `src/deployment.py` | costs, warming, settings, ablations, resolution, scale; site-informed counterfactual simulations at the trial locations |
| `src/validate_pv*.py`, `src/analysis_pvbias.py`, `src/validate_tracker.py`, `src/analysis_tracker_decision.py`, `src/analysis_tracker_shading.py` | comparison with PVGIS and pvlib; field trials under trackers |
| `src/make_tables.py`, `src/figures_revision.py`, `src/fig_*.py` | tables and figures of the manuscript |
| `run_revision_training.sh`, `run_revision_eval.sh` | training, tuning and evaluation queues of the current version |
| `data/` | sites, shade-response ensembles, tracker trials with sources |
| `results/` | result tables; files starting with `rev_` belong to the current version |
| `manuscript/` | LaTeX source and figures (`build.sh` compiles the supplement and the main text) |

The other scripts in `src/` and the other `run_*.sh` files belong to earlier versions of the analysis and are kept for reference.

## Reproduction

```bash
pip install torch numpy pandas scipy pyarrow xarray netCDF4 matplotlib cartopy cma
# inputs: SPAM 2010 v2r0 harvested / physical area CSV, GGCMI Phase 3 calendars (see select_sites.py)
python src/select_sites.py && python src/download_weather.py && python src/data.py
bash run_revision_training.sh
for s in 0 1 2; do python src/tune_crop_window.py $s; python src/tune_cumulative.py $s; done
python src/recent_seasons.py all
bash run_revision_eval.sh
python src/analysis_main.py && python src/analysis_response.py && python src/analysis_secondary.py && python src/analysis_replication.py
python src/validate_tracker.py && python src/analysis_tracker_decision.py && python src/analysis_tracker_shading.py && python src/deployment.py
python src/figures_revision.py && python src/fig_tracker.py && python src/make_tables.py && bash manuscript/build.sh
```

On four CPU cores the training and tuning take about two hours and the evaluation several hours.
