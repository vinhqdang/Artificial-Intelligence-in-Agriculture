#!/bin/bash
# Trains and tunes everything with history-only preprocessing. Three training runs (about 4.5 GB each)
# and one tuning job at a time, single-threaded; a job whose output exists is skipped.
cd "$(dirname "$0")"; export AV_THREADS=1 OMP_NUM_THREADS=1
J=results/models; mkdir -p $J
job() { out=$1; shift; [ -f "$out" ] || echo "($*) > $out.log 2>&1"; }
{
  job results/rue_new.done "python3 src/calibrate_shade.py && python3 src/calibrate_shade.py field && touch results/rue_new.done"
  for sp in 0 1 2; do job results/phenology_tuning_new$sp.done "python3 src/tune_phenology.py $sp && touch results/phenology_tuning_new$sp.done"; done
  job results/e2_new.done "AV_TARGETS=ml python3 src/calibrate_gradient.py && touch results/e2_new.done"
  job results/e3_new.done "AV_TARGETS=ml AV_SUFFIX=3 AV_SIGMA=0.2 python3 src/calibrate_gradient.py && touch results/e3_new.done"
  for sp in 0 1 2; do job results/budget_tuning_split$sp.json "python3 src/tune_budget.py $sp"; done
  for s in 1 2 3; do for sp in 0 1 2; do job results/ramp_new_${sp}_$s.done "python3 src/tune_ramp.py $s $sp && touch results/ramp_new_${sp}_$s.done"; done; done
  for sp in 0 1 2; do job $J/sals_s${sp}_seed0.pt "python3 src/run_train.py sals_s${sp}_seed0 split=$sp seed=0"; done
  for s in 1 2; do for sp in 0 1 2; do job $J/sals_s${sp}_seed$s.pt "python3 src/run_train.py sals_s${sp}_seed$s split=$sp seed=$s"; done; done
  job $J/abl_nostress.pt "python3 src/run_train.py abl_nostress split=0 seed=0 stress=0"
  job $J/abl_baseonly.pt "python3 src/run_train.py abl_baseonly split=0 seed=0 scen=baseline"
  job $J/rob2_s0.pt "while [ ! -f results/e2_new.done ]; do sleep 20; done; python3 src/run_train.py rob2_s0 split=0 seed=0 theta=1 post=shade_posterior_ml.json jhi=0.25"
} > results/jobs.out
grep run_train results/jobs.out > results/jobs_train.out; grep -v run_train results/jobs.out > results/jobs_tune.out
xargs -P 3 -I{} bash -c '{}' < results/jobs_train.out &
xargs -P 1 -I{} bash -c '{}' < results/jobs_tune.out &
wait
echo training finished
