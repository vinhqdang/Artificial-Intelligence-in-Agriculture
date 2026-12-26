#!/bin/bash
# Component rollouts (src/components.py) of every controller on all held-out crop-site pairs. Four single-thread jobs at a time, restartable.
# The first block is the main comparison; later blocks are climates, density resolution, canopy cooling, forecast errors, layouts, ablations and preprocessing.
cd "$(dirname "$0")"; export AV_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results/comp
ramp() { python3 - "$1" <<'PY'
import json, sys
sp = int(sys.argv[1]); b = f"results/ramp_tuning{'' if sp == 0 else f'_split{sp}'}_s"
print(",".join(f"{x:.6g}" for x in max((json.load(open(f"{b}{s}.json")) for s in (1, 2, 3)), key=lambda d: d["e_at_floor"])["params"]))
PY
}
win() { python3 -c "
import pandas as pd; d=pd.read_csv('results/phenology_tuning' + ('' if $1==0 else '_split$1') + '.csv'); r=d.loc[d.e_at_floor.idxmax()]; print(f'{r.a:g},{r.b:g}')"; }
bud() { python3 -c "
import json; d=json.load(open('results/budget_tuning_split$1.json')); print(','.join(f'{x:g}' for x in d['window']+d['target']))"; }
cwin() { python3 -c "
import json; d=json.load(open('results/crop_window_split$1.json')); print(','.join(f'{x:g}' for x in d['a']+d['b']))"; }
cum() { python3 -c "import sys; sys.path.insert(0,'src'); import pooled as Q; print(Q.spec('cumbudget', $1))"; }   # needs src/tune_cumulative.py
for sp in 0 1 2; do R[$sp]=ramp:$(ramp $sp); W[$sp]=window:$(win $sp); B[$sp]=budget:$(bud $sp); done
C="python3 src/components.py"
{
  for m in static phenology seasonal seasonal_calendar seasonal_physio stress; do echo "$C u $m"; done
  for sp in 0 1 2; do for m in ${R[$sp]} ${W[$sp]} ${B[$sp]} net:sals_s${sp}_seed0 net:sals_s${sp}_seed1 net:sals_s${sp}_seed2; do echo "$C $sp $m"; done; done
  for sp in 0 1 2; do echo "$C $sp cropwindow:$(cwin $sp)"; echo "$C $sp $(cum $sp)"; done
  echo "$C 0 net:abl_nostress"; echo "$C 0 net:abl_baseonly"; echo "$C 0 net:rob2_s0"
  echo "$C u phenology step=0.005"
  for sp in 0 1 2; do for m in ${R[$sp]} net:sals_s${sp}_seed0 net:sals_s${sp}_seed1 net:sals_s${sp}_seed2; do echo "$C $sp $m step=0.005"; done; done
  for sc in +3C +1.5C +2C; do
    for m in static phenology seasonal_physio stress; do echo "$C u $m scen=$sc"; done
    for sp in 0 1 2; do for m in ${R[$sp]} net:sals_s${sp}_seed0 net:sals_s${sp}_seed1 net:sals_s${sp}_seed2; do echo "$C $sp $m scen=$sc"; done; done
  done
  for m in phenology; do echo "AV_CALIB=full $C u $m"; done
  for sp in 0 1 2; do for m in ${R[$sp]} net:sals_s${sp}_seed0 net:sals_s${sp}_seed1 net:sals_s${sp}_seed2; do echo "AV_CALIB=full $C $sp $m"; done; done
  for k in 0 2; do echo "$C u phenology kappa=$k"; echo "$C u static kappa=$k"
    for sp in 0 1 2; do for m in ${R[$sp]} net:sals_s${sp}_seed0 net:sals_s${sp}_seed1 net:sals_s${sp}_seed2; do echo "$C $sp $m kappa=$k"; done; done; done
  for n in 0 2 3; do for sp in 0 1 2; do for m in net:sals_s${sp}_seed0 ${B[$sp]}; do echo "$C $sp $m noise=$n"; done; done; done
  for r in 45 80; do for m in static phenology; do echo "AV_MAXROT=$r $C u $m suffix=_rot$r"; done
    for sp in 0 1 2; do for m in ${R[$sp]} net:sals_s${sp}_seed0; do echo "AV_MAXROT=$r $C $sp $m suffix=_rot$r"; done; done; done
  for r in 60 30; do for m in static phenology; do echo "AV_MAXRATE=$r $C u $m suffix=_rate$r"; done      # largest rotation between two hours (degrees)
    for sp in 0 1 2; do for m in ${R[$sp]} cropwindow:$(cwin $sp) net:sals_s${sp}_seed0; do echo "AV_MAXRATE=$r $C $sp $m suffix=_rate$r"; done; done; done
  for a in 0 30; do echo "$C u fixed:$a"; done
  # crop-specific window in every setting of the other controllers
  for sp in 0 1 2; do CW=cropwindow:$(cwin $sp)
    for sc in +3C +1.5C +2C; do echo "$C $sp $CW scen=$sc"; done; echo "AV_CALIB=full $C $sp $CW"
    for k in 0 2; do echo "$C $sp $CW kappa=$k"; done; for r in 45 80; do echo "AV_MAXROT=$r $C $sp $CW suffix=_rot$r"; done; echo "$C $sp $CW step=0.005"; done
  # frozen controllers on the seasons 2020-2024 (needs src/recent_seasons.py; protocol in REPLICATION_PROTOCOL_2020_2024.md)
  for m in static phenology; do echo "$C u $m scen=recent"; done
  for sp in 0 1 2; do for m in ${R[$sp]} cropwindow:$(cwin $sp) net:sals_s${sp}_seed0 net:sals_s${sp}_seed1 net:sals_s${sp}_seed2; do echo "$C $sp $m scen=recent"; done; done
} > results/eval_jobs.out
xargs -P 4 -I{} bash -c '{}' < results/eval_jobs.out
echo evaluation finished
