# BrainHack genetic algorithm agent

A Bomberman-style game agent trained by evolution instead of gradient descent. I wrote it for the autonomous agent challenge at BrainHack TIL-AI 2026, where my team, no-mistakes, reached the finals in the Novice category.

There are two versions here:

- **The hackathon version**, in `ga/` and `agent/`. It is also tagged `hackathon-2026`.
- **An improved version**, in `improved/`. We were a bit sad that we lost, so after the hackathon I kept playing with it to see if we could have done better. It was not used at the event.

Six agents share a 16 x 16 grid for 200 steps. Each one sees only a small cone in front of it and picks one of six actions: move forward or backward, turn left or right, stay, or place a bomb.

## How the hackathon version works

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

## The improved version

Training was held back by the game, not the network: one match took about 5 seconds. So the first step was rewriting the game in JAX (`improved/sim.py`), so that a GPU can play about 1,000 matches a second. The rest followed from that:

| | Hackathon | Improved |
|---|---|---|
| Agent | About 490,000 weights reading raw views | 698 weights scoring where to go, with a memory of the map |
| Score to maximise | Game score with penalties and bonuses | Plain game score |
| Starting positions | The first one | All six |
| Games per agent per generation | 2, then 12 for the top 10 | 12, then 96 for the top 16 |
| Luck | Different games for each agent | Same opponents and random moves for everyone |
| Mutation | One rate for the whole population | Each agent carries its own, and it evolves |
| Opponents | Random until it scores 700 ten times in a row, then harder ones | Random agents mixed with past champions |

The improved agent is also given more to work with. It knows the fixed Novice map, including where tiles appear, and I designed its inputs by hand. It would need retraining for a different map.

![One match with three improved agents in blue and three hackathon agents in red](improved/match.gif)

*One full match in the original game. The improved agents are blue and the hackathon version is red. Both trained for 30 minutes, and the hackathon version is a new run, not the model from the event.*

### Results

Both versions trained for 30 minutes on the same Colab L4 GPU, twice each. They were then scored in the organisers' original game, 60 games per line per run. These are averages of the two runs.

| Average score per agent | Hackathon | Improved |
|---|---|---|
| Against five random agents | 405 | 829 |
| Against five rule-based A* agents | 248 | 640 |
| Three of each in the same game | 5 | 426 |
| From the first starting position, against random agents | 604 | 870 |
| From the first starting position, against A* agents | 407 | 446 |

- The hackathon version only trains from the first starting position, so the last two rows are the fairest to it. They use 20 games each, and the A* row is too close to call.
- To train on a GPU, the hackathon version was moved to the fast game too (`improved/baseline.py`), without its A* training stage. In these runs it never scored high enough to leave the first stage, so that stage would not have been reached.
- These are new runs. They are not the models or scores from the event.
- The changes were made together, so the table does not show how much each one helped.

The fast game matches the original closely but not perfectly. Over 14,400 observations with trained agents playing, 5 checks differed, both times after neighbouring bombs went off together. The timer shown when bombs share a square can also differ.

### Try it

```bash
pip install -r requirements.txt jax          # on a GPU machine: "jax[cuda12]"

python improved/evolve.py --minutes 30       # train, best on a GPU
python improved/test_sim.py 6                # check the fast game against the original
python improved/compare.py --improved improved/champion.npz

# On a Colab GPU: train both versions, then compare them
bash improved/colab.sh 30 "0 1"
```

`improved/champion.npz` is the agent from the second run.

## The rematch

[Overflow](https://github.com/Overflow-Brainhack/til-26-overflow) finished as first runner-up in the Novice category and published their bot, including its trained network. So I kept going until my agent could beat it.

![A typical match, my agents in blue and Overflow in red](improved/rematch.gif)

*A typical match, not the best one: its winning margin is the closest to the median of the 100.*

| Matches won out of 100, three agents each | Overflow | NoBrainNoHack | melanie-minions |
|---|---|---|---|
| Best agent from the genetic algorithm | 30 | 35 | 82 |
| Network copying my own planning bot | 31 | 34 | 72 |
| The same network after 43 minutes of an evolution strategy | 37 | 36 | 85 |
| The same network after 125 minutes of an evolution strategy | 32 | 38 | 84 |
| The same network after 43 minutes of PPO | **84** | **81** | **100** |

The PPO agent averaged 326 points against Overflow's 257. Alone against five of Overflow's agents, it won 28 of 30 matches. A move takes about 1 ms on my PC, without a GPU.

How it was tested:

- Every way to split the six seats three against three (20 line-ups), played five times each in the organisers' original game. A side wins if its agents average the higher score.
- None of these three teams' bots were used in training, and the agent was not chosen by its results against Overflow.
- These are offline matches on my own computer against the bots each team published. They are not an official rematch and don't change the event's results.
- melanie-minions' bot also used a small trained network that isn't published, so it plays without it here. NoBrainNoHack plays its default scripted bot.

### What I tried, in order

1. **Longer evolution.** Hours more training raised the score on my own test but not the wins against Overflow. The test only had opponents from the same family, so it rewarded beating copies of myself.
2. **Easier levels first (a curriculum).** It mostly did worse than playing full games from the start.
3. **Looking ahead, like a chess engine** (`improved/search.py`). It searches 12 moves ahead and evolution tunes how it scores positions. It won 19 of 100 against NoBrainNoHack, fewer than the network it was meant to replace.
4. **Copying my own planning bot** (`improved/teacher.py`, `improved/imitate.py`). The network learned to make the same move about 90% of the time. That only matched the best evolved agent, but it was a much better place to start from.
5. **PPO from that network** (`improved/ppo.py`). PPO learns from every move, while evolution only sees the final score. It trains against older versions of itself, evolved agents and scripted styles, and a larger network that starts at zero adds corrections to the copied one.
6. **A smarter evolution from the same network** (`improved/es.py`), to check whether the starting point alone explained the win. It tries small random changes around one network and moves in the direction that worked on average. With the same 43 minutes, the same type of GPU and the same training opponents, it improved a little and then stopped. PPO could also use a larger network, so this compares the two setups, not only the two methods.

The steps changed more than one thing at a time, so this doesn't show how much each part of the last one helped.

```bash
# Play the agent against another team's published bot
python improved/overflow.py improved/agents/ppo.npz --repo path/to/til-26-overflow

# Train it again on a GPU
cd improved/agents
python ../ppo.py --minutes 45 --start copied.npz --foes champion_*.npz --out ../runs/ppo
```

## Run the hackathon version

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
| `improved/` | The version made after the event: fast game, agents, trainers, comparison and match recorder |
| `improved/agents/` | The agents from the rematch |
| `til_environment/` | The game itself, from the organisers |

## About this copy

- I published this in December 2026, after the event. The trainers, tools and agent classes are the ones I used at the time, with only a few printed labels and comments changed.
- At the event, the second training phase used a teammate's stronger bot as the opponent. That bot isn't included, so `advanced_opponent.py` now uses my A* agent instead. Training results will differ from the event.
- No trained model from the event is included.
- All rule-based opponents in a game share one agent object, so its map memory mixes between them. That is how it ran at the event.

## Credits

`til_environment/` is from [til-ai/til-26-ae](https://github.com/til-ai/til-26-ae) by the BrainHack TIL-AI organisers, under the MIT License in `til_environment/LICENSE`. A few comments were removed and the code is unchanged.

The rematch plays the bots published by [Overflow](https://github.com/Overflow-Brainhack/til-26-overflow), [melanie-minions](https://github.com/ethankok/til-ai-2026-melanie-minions) and [NoBrainNoHack](https://github.com/thenewgoat/til-ai-26-nobrainnohack-AE-NLP). Their code isn't included here.
