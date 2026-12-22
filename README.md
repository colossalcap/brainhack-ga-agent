# BrainHack genetic algorithm agent

A Bomberman-style game agent trained by evolution instead of gradient descent. I wrote it for the autonomous agent challenge at BrainHack TIL-AI 2026, where my team, no-mistakes, reached the finals in the Novice category.

Six agents share a 16 x 16 grid for 200 steps. Each one sees only a small cone in front of it and picks one of six actions: move forward or backward, turn left or right, stay, or place a bomb.

## How it works

1. Start with 100 neural networks with random weights.
2. Each network plays several full games. Its fitness is the game score, minus penalties for wasted bombs, standing still and spinning, plus a small bonus for exploring.
3. The best 10 survive unchanged. The rest are replaced by mutated children of tournament winners.
4. Opponents get harder as the population improves: random agents first, then a rule-based A* agent, then a league of past champions.
5. If progress stalls for 50 generations, part of the population is reset.

The network takes the current and previous view plus the agent's position, health, bombs and legal actions. It has hidden layers of 256, 128 and 64 units, about 490,000 weights in total. The training loop is plain NumPy across several processes. PyTorch is only used to export and run the final model.

There are two trainers:

| | `train_ga.py` | `train_ga_v2.py` |
|---|---|---|
| New networks | Uniform crossover, then mutation | Mutation only |
| When progress stalls | Replaces 70% with random networks | Restarts from copies of the best network, partly perturbed |
| Champions kept as opponents | Added if different enough from the others | Added after a check on separate seeds |
| Facing direction | One number | Four on/off inputs |

## Run it

You need Python 3.10.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Quick check, under a minute on a laptop
python ga/train_ga.py --generations 2 --population 6 --elite 2 --base-rounds 1 --elite-rounds 1 --workers 2

# Full run
python ga/train_ga.py --generations 1000 --workers 2

# See how a trained model behaves
python ga/diagnose_model.py --model model.pt --episodes 5
```

Training is limited by the game simulation, so more processor cores help and a GPU does not. Each worker runs its own game, so watch memory before raising `--workers`.

## What's here

| Path | Contents |
|---|---|
| `ga/` | Both trainers, the rule-based agent, and tools to diagnose and record trained models |
| `agent/` | The classes that load a trained model and choose actions in the competition container |
| `til_environment/` | The game itself, from the organisers |

## About this copy

- I published this in December 2026, after the event. The trainers, tools and agent classes are the ones I used at the time, with only a few printed labels and comments changed.
- At the event, the second training phase used a teammate's stronger bot as the opponent. That bot isn't included, so `advanced_opponent.py` now uses my A* agent instead. Training results will differ from the event.
- No trained model is included.
- All rule-based opponents in a game share one agent object, so its map memory mixes between them. That is how it ran at the event.

## Credits

`til_environment/` is from [til-ai/til-26-ae](https://github.com/til-ai/til-26-ae) by the BrainHack TIL-AI organisers, under the MIT License in `til_environment/LICENSE`. A few comments were removed and the code is unchanged.
