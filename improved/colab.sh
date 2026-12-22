#!/bin/bash
# Trains both versions for the same time on the same GPU, then compares them in
# the original game. In a Colab GPU notebook: !bash improved/colab.sh 30 "0 1"
minutes=${1:-30}
seeds=${2:-0}
cd "$(dirname "$0")/.."
pip install -q --ignore-requires-python pettingzoo==1.25.0 gymnasium==1.1.1 pygame mazelib omegaconf perlin-noise imageio 2>&1 | grep -i error
for seed in $seeds; do
  python improved/evolve.py --minutes "$minutes" --seed "$seed" --out "improved/runs/improved$seed" > "improved_$seed.log" 2>&1
  tail -n 1 "improved_$seed.log"
  echo "CHAMPION $seed $(python -c "import numpy as np, base64; print(base64.b64encode(np.load('improved/runs/improved$seed/champion.npz')['genes'].astype('float32').tobytes()).decode())")"
  python improved/baseline.py --minutes "$minutes" --seed "$seed" --out "improved/runs/hackathon$seed" > "hackathon_$seed.log" 2>&1
  tail -n 1 "hackathon_$seed.log"
  echo "COMPARE $seed"
  JAX_PLATFORMS=cpu python improved/compare.py --games 60 --workers "$(nproc)" --out "improved/runs/compare$seed.json" \
    --improved "improved/runs/improved$seed/champion.npz" --hackathon "improved/runs/hackathon$seed/champion.npz" 2>&1 | tail -n 12
done
for f in improved_*.log hackathon_*.log; do echo "LOG $f"; grep vs_random "$f" | awk 'NR%8==0' | tail -n 30; done
echo FINISHED
