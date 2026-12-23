#!/bin/bash
# Does the curriculum work once mutation is turned back up on every new level?
# Two runs with levels and one without, the same time each, small network.
#   !bash improved/fix_test.sh 20
minutes=${1:-20}
out=${2:-improved/runs/fix}
cd "$(dirname "$0")/.."
mkdir -p "$out"
common="--minutes $minutes --min-step 0.01 --focus 60"
levels="--levels --level-step 0.05 --level-minutes 1.2"
for run in "levels-0 --seed 0 $levels" "plain-0 --seed 0" "levels-1 --seed 1 $levels"; do
  set -- $run
  name=$1; shift
  echo "RUN $name"
  python improved/evolve.py $common "$@" --out "$out/$name" 2>&1 | tee "$out/$name.log" | grep -E 'done after|"best"|Error'
  echo "CHAMPION $name $(python -c "import numpy as np, base64; print(base64.b64encode(np.load('$out/$name/champion.npz')['genes'].astype('float32').tobytes()).decode())")"
done
python improved/levels.py "$out"/*/champion.npz | tee "$out/scores.txt"
echo FIXTESTDONE
