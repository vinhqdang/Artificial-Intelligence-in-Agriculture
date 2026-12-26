# Out-of-time replication on the seasons 2020-2024: protocol

Written before any controller was evaluated on these seasons. The comparisons on 2015-2019, including the one with the crop-specific window that was added
after earlier results were known, are treated as exploratory; this file fixes the test that checks them on seasons nobody has looked at.

**Frozen.** Everything: the three spatial splits and their 222 held-out pairs; the three SALS networks per split; the CMA-ES schedules, tuned windows and
crop-specific windows of each split; the thermal requirement and calendar of each site; the main shade response; the density of each pair and controller,
designed from the seasons 2001-2014. Nothing is trained, tuned or designed again.

**New.** NASA POWER weather for the seasons sown in 2020-2024 (365 days each). Seasons with an open-field yield below 0.2 t/ha are left out, as before.

**Primary comparison.** SALS minus crop-specific window, land-equivalent ratio (LER) at the frozen densities, mean over pairs, 10-degree block bootstrap,
5000 draws. Prediction: equivalent for a margin of 0.01 (two one-sided tests at 5 %: the 90 % interval lies within +-0.01).

**Secondary comparisons** (95 % intervals), with the predicted sign
1. phenology rule minus standard tracking: positive
2. CMA-ES schedule minus phenology rule: positive
3. SALS minus CMA-ES schedule: positive
4. crop-specific window minus CMA-ES schedule: positive
5. share of pairs whose mean retention is at least 0.9: below 75 % for every controller

**Reported whatever the outcome:** electricity, retention, shares of seasons and pairs at the floor, LER for the five controllers; the comparisons above; the
primary comparison by crop (descriptive). Analysis script: `src/analysis_replication.py`.
