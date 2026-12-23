#!/bin/bash
# Trains four agents for the same time each: small and big networks, with and
# without the levels. Then scores all of them on every level and against the
# strategies none of them trained on. In a Colab GPU notebook:
#   !bash improved/levels.sh 40
minutes=${1:-40}
seed=${2:-0}
out=${3:-improved/runs/levels$seed}
cd "$(dirname "$0")/.."
mkdir -p "$out"
for size in big small; do
  for way in levels plain; do
    name="$size-$way"
    flags="--size $size"
    [ "$way" = levels ] && flags="$flags --levels"
    python improved/evolve.py --minutes "$minutes" --seed "$seed" $flags --out "$out/$name" 2>&1 | tee "$out/$name.log" | grep -E 'done after|"best"' | awk 'NR%5==0 || /done/'
    echo "CHAMPION $name $(python -c "import numpy as np, base64; print(base64.b64encode(np.load('$out/$name/champion.npz')['genes'].astype('float32').tobytes()).decode())")"
  done
done
python improved/levels.py "$out"/*/champion.npz | tee "$out/scores.txt"
echo FINISHED
