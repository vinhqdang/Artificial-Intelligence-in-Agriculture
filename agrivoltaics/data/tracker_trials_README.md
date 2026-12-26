# Field trials under solar trackers (`tracker_trials.csv`)

20 treatment-year comparisons of yield under trackers and in the open field, from four experiments at three locations.
None of them was used to calibrate the simulator.

| Trial | Crop | Tracker | Source |
|---|---|---|---|
| Purdue (ACRE), Indiana, 2019-2022 | maize | single axis | 10.1038/s44264-026-00141-0 |
| Borgo Virgilio (Mantova), Italy, 2022-2023 | durum wheat, whole crop | dual axis | 10.1007/s10457-024-00979-8 |
| Borgo Virgilio (Mantova), Italy, 2021-2024 | potato | dual axis | 10.1016/j.atech.2026.101989 |
| Monticelli d'Ongina, Italy, 2021 | soybean | dual axis | 10.3390/horticulturae8121160 |

Values were taken from the extraction tables of Kaymaz Ozcanli et al., Zenodo 10.5281/zenodo.24116963 (CC BY 4.0).
The soybean, potato and durum wheat values and dates were also checked in the articles.

Maize
- `Full` is the area below contiguous modules (reported shading 20-25%; 0.225 is used and both ends are run), `Half` the area
  below modules in a checkerboard pattern (about 12%). The labels follow the published treatment-level observations and
  the data set of the trial (10.4231/0JKD-A159). The mean loss of `Full` is 5.5% over 2019-2022 and 7.7% over 2020-2022.
- `python3 src/validate_tracker.py --swap` exchanges the shading of the two treatments (sensitivity; files `*_swap.csv`).
- Sowing and harvest: 2020 checked in Gupta et al. (10.1016/j.crsus.2024.100148, same site). **The dates of 2019, 2021 and
  2022, the shading and the cultivar note were taken from a quotation of 10.1038/s44264-026-00141-0; check them in the article.**

Open points
- Seasons use the calendar of each trial (`sow_doy`, `mat_doy`; `season_dates` where a row covers several seasons). Shifting all
  dates by 15 days either way changes the pooled RMSE of the simulator by less than 0.01.
- Shading is measured with a PAR sensor only for wheat; for potato and soybean it was modelled by the authors.
- The treatments of one trial share a control, so the 20 comparisons are not independent.
- Three of the four trials use dual-axis trackers; the simulator has a single axis.

Left out, with reasons
- Wheat, Sihong, China (10.3390/su18105164, single axis): the reported light values are ambiguous.
- Wheat, Bar-Ilan, Israel (10.3390/agronomy16161530, single axis): containers, and the open-field reference is not from the experiment.
- Maize, Purdue 2020 (10.1016/j.crsus.2024.100148): same site and year as above.
- Potato 2021 under a shading net (no tracker), and tracker studies that give simulated yields only (10.1007/s10457-025-01144-5).
- Rice, Japan (10.1117/1.jpe.15.032704, dual axis; 10.1007/s42106-026-00442-x, monthly manual tilt): no shading reported.
- Maize, Montpellier (10.1016/j.agwat.2023.108187, single axis): already used in the calibration of the paper.

Run `python3 src/validate_tracker.py` (about 20 s); output in `results/tracker_validation.csv` and `results/tracker_validation_summary.csv`.
