# BrainHack Bomberman agent

[![Tests](https://github.com/colossalcap/brainhack-ga-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/colossalcap/brainhack-ga-agent/actions/workflows/tests.yml)

An agent that learned to play a Bomberman-style game, first with a genetic algorithm and later with reinforcement learning (PPO). I wrote the first version for the autonomous agent challenge at BrainHack TIL-AI 2026, where my team, no-mistakes, reached the finals in the Novice category. Afterwards I kept improving it until it could beat the bots that other finalists had published.

![A match from the arena final that my agent won on the last step](improved/arena.gif)

*My agent against three other teams' bots. This is a highlight, not a typical match: my agent takes the lead on the last step.*

## Results

| Test | Result |
|---|---|
| Against Overflow, Novice first runner-up, three agents each | Won 99 of 100 matches |
| Against NoBrainNoHack and melanie-minions, three agents each | Won 96 and 100 of 100 |
| Four teams' bots in the same match | First in 99 of 144 matches |
| Speed of the rewritten game | About 1,000 matches a second on a GPU, from about 5 seconds a match |

These are matches I ran on my own computer after the event, in the organisers' original game, against the bots each team published. They are not official and don't change the event's results. [How they were tested](#how-the-rematch-was-tested).

## The game

Six agents share a 16 x 16 grid for 200 steps. They score points by collecting tiles, damaging enemies and destroying bases. Each agent sees only a small cone in front of it and picks one of six actions: move forward or backward, turn left or right, stay, or place a bomb.

## What's here

| Path | Contents |
|---|---|
| [`ga/`](ga) | **Hackathon version**: two trainers, a rule-based opponent, and tools to inspect and record trained networks |
| [`agent/`](agent) | The class that plays a trained network in the competition container |
| [`improved/`](improved) | **Improved version**, made after the event: the fast game, new trainers, match runners and recorders |
| [`improved/agents/`](improved/agents) | Trained agents from the rematch. `ppo_final.npz` is the best one |
| [`tests/`](tests) | Automated tests for both versions |
| [`til_environment/`](til_environment) | The game itself, from the organisers |

## Quick start

You need Python 3.10.

```bash
git clone https://github.com/colossalcap/brainhack-ga-agent.git
cd brainhack-ga-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # for training on an NVIDIA GPU, also: pip install "jax[cuda12]"
```

```bash
# Score the best agent against random moves and the rule-based bot
python improved/compare.py --improved improved/agents/ppo_final.npz

# Train the improved version (best on a GPU)
python improved/evolve.py --minutes 30

# Train a tiny hackathon version, to see it work
python ga/train_ga.py --generations 2 --population 6 --elite 2 --base-rounds 1 --elite-rounds 1 --workers 2

# Run the tests
pip install pytest
pytest
```

## The hackathon version

This version evolves a neural network instead of training it with gradients:

1. Start with 100 networks with random weights, about 490,000 each.
2. Let each one play several full games. Its fitness is the game score, minus penalties for wasted bombs, standing still and spinning, plus a small bonus for exploring.
3. Keep the best 10 unchanged. Fill the other places with mutated children of the winners of small tournaments.
4. Make the opponents harder as the networks improve: random moves, then a rule-based bot, then past champions.
5. If progress stalls for 50 generations, replace part of the population.

The network sees the current and previous view, plus the agent's position, health, bombs and legal actions. The training loop is plain NumPy across several processes, and PyTorch only exports and runs the final model.

There are two trainers:

| | `train_ga.py` | `train_ga_v2.py` |
|---|---|---|
| New networks | Mix two parents, then mutate | Mutate one parent |
| When progress stalls | Replaces 70% with random networks | Restarts from changed copies of the best network |
| Past champions as opponents | Added if different enough from the others | Every new best is added |
| Facing direction | One number | Four on/off inputs |

```bash
python ga/train_ga.py --generations 1000 --workers 2               # full training run
python ga/diagnose_model.py --model model.pt --episodes 5          # what does it actually do?
python ga/visualize_evolution.py --model model.pt                  # record a video
```

Training is limited by the game, so more processor cores help and a GPU does not. Each worker runs its own game, so watch memory before raising `--workers`.

### Fixed since the event

The [`hackathon-2026`](https://github.com/colossalcap/brainhack-ga-agent/tree/hackathon-2026) tag keeps the code as I used it at the event, apart from a few labels and comments. Going back over it, I found faults that had made training weaker than intended. They are fixed on `main`:

- The rule-based opponents made only their first move by the rules. After that, random moves or past champions took over.
- The extra games meant for the 10 best networks mostly went to others, and restarts could throw away some of the best.
- Past champions playing as opponents were shown another agent's previous view as their own.

No trained model from the event is included. At the event, the second training phase used a teammate's stronger bot, which isn't included either, so it now uses my rule-based one.

## The improved version

One match took about 5 seconds, so the game was holding training back, not the network. I first rewrote the game in JAX ([`improved/sim.py`](improved/sim.py)), which lets a GPU play about 1,000 matches a second. The rest followed from that:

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

### Improved against hackathon

Both versions trained for 30 minutes on the same Colab L4 GPU, twice each. They were then scored in the original game, 60 games per line per run. These are averages of the two runs. [`champion.npz`](improved/champion.npz) is the improved agent from the second run.

| Average score per agent | Hackathon | Improved |
|---|---|---|
| Against five random agents | 405 | 829 |
| Against five rule-based agents | 248 | 640 |
| Three of each in the same game | 5 | 426 |
| From the first starting position, against random agents | 604 | 870 |
| From the first starting position, against rule-based agents | 407 | 446 |

![One match with three improved agents in blue and three hackathon agents in red](improved/match.gif)

*One full match in the original game, improved agents in blue and hackathon agents in red.*

What to keep in mind:

- These are new runs, not the models or scores from the event. The hackathon version was moved to the fast game too ([`improved/baseline.py`](improved/baseline.py)), without the training faults above and without its rule-based phase. It never scored high enough to reach that phase.
- The hackathon version only trains from the first starting position, so the last two rows are the fairest to it. They use 20 games each, and the last one is too close to call.
- The rule-based bot is a weak opponent. It misreads part of its view, so it often heads for tiles that aren't there. I left it that way because these scores were measured against it.
- The changes were made together, so the table does not show how much each one helped.
- The fast game matches the original closely but not perfectly. Over 14,400 observations, 5 checks differed, both times after neighbouring bombs went off together. The timer shown when bombs share a square can also differ.

To repeat the comparison on a Colab GPU, run `bash improved/colab.sh 30 "0 1"`. To check the fast game against the original, run `python improved/test_sim.py 6`.

## The rematch

[Overflow](https://github.com/Overflow-Brainhack/til-26-overflow) finished as first runner-up in the Novice category and published their bot, including its trained network. So I kept going until my agent could beat it.

| Matches won out of 100, three agents each | Overflow | NoBrainNoHack | melanie-minions |
|---|---|---|---|
| Best agent from the genetic algorithm | 30 | 35 | 82 |
| Network copying my own planning bot | 31 | 34 | 72 |
| The same network after 43 minutes of an evolution strategy | 37 | 36 | 85 |
| The same network after 125 minutes of an evolution strategy | 32 | 38 | 84 |
| The same network after 43 minutes of PPO | 84 | 81 | 100 |
| The same agent after about an hour more of PPO, mostly on a faster GPU | **99** | **96** | **100** |

The final agent averaged 367 points against Overflow's 222. Alone against five of Overflow's agents, it won all 30 matches. A move takes about 1 ms on my PC, without a GPU.

![A typical match, my agents in blue and Overflow in red](improved/rematch.gif)

*A typical match for the agent after 43 minutes of PPO: its winning margin is the closest to the median of the 100.*

### How I got there

1. **Longer evolution.** Hours more training raised the score on my own test but not the wins against Overflow. The test only had opponents from the same family, so it rewarded beating copies of myself.
2. **Easier levels first** ([`levels.py`](improved/levels.py)). This mostly did worse than playing full games from the start.
3. **Looking ahead, like a chess engine** ([`search.py`](improved/search.py)). It searches 12 moves ahead, and evolution tunes how it scores positions. It won 19 of 100 against NoBrainNoHack, fewer than the network it was meant to replace.
4. **Copying my own planning bot** ([`teacher.py`](improved/teacher.py), [`imitate.py`](improved/imitate.py)). The network learned to make the same move about 90% of the time. That only matched the best evolved agent, but it was a much better place to start from.
5. **PPO from that network** ([`ppo.py`](improved/ppo.py)). PPO learns from every move, while evolution only sees the final score. It trains against older versions of itself, evolved agents and scripted styles, and a larger network that starts at zero adds corrections to the copied one.
6. **A smarter evolution from the same network** ([`es.py`](improved/es.py)), to check whether the starting point alone explained the win. With the same 43 minutes, type of GPU and training opponents, it improved a little and then stopped. PPO could also use a larger network, so this compares the two setups, not only the two methods.

The steps changed more than one thing at a time, so this doesn't show how much each part of the last one helped.

### How the rematch was tested

- Every way to split the six seats three against three (20 line-ups) was played five times in the original game. A side wins if its agents average the higher score.
- No other team's bot was used in training. The final agent was picked from three later versions by its results against melanie-minions and Turingers only.
- melanie-minions' bot also used a small trained network that isn't published, so it plays without it here. In this table NoBrainNoHack plays the default scripted bot from their [first repository](https://github.com/thenewgoat/til-ai-26-nobrainnohack-AE-NLP).

## The arena

For a last test, four bots played in the same match. I looked for teams that had published a bot and let six of them play a qualifier, without mine. The top three then played my agent:

| Final, 144 matches | Average score | Finished first |
|---|---|---|
| **My agent** | **358** | **99** |
| BenBotV3 | 247 | 23 |
| Overflow | 224 | 11 |
| NoBrainNoHack | 207 | 12 |

One match was a tie for first place, so it counts twice. The game has six seats, so in every match two of the four bots had a second agent, and their two scores were averaged. Every bot got the extra seat and each starting position equally often, and the seatings were fixed before the first match. BenBotV3 was built for the Advanced category, where the maps differ, while my agent knows the Novice map.

<details>
<summary>Results of the qualifier</summary>

| 120 matches, one agent each | Average score | Finished first |
|---|---|---|
| [Overflow](https://github.com/Overflow-Brainhack/til-26-overflow), Novice first runner-up | 428 | 42 |
| [BenBotV3](https://github.com/Rz108/tilai-26-benbotv3), 5th in Advanced by their own account | 424 | 36 |
| [NoBrainNoHack](https://github.com/shiverin/til-ai-26), the version from the finals | 415 | 34 |
| [melanie-minions](https://github.com/ethankok/til-ai-2026-melanie-minions) | 268 | 4 |
| [Turingers](https://github.com/edwardlaiyc/Turingers-TIL-AI-26) | 175 | 4 |
| [Pandamonium](https://github.com/Manutd1234/BrainHack-TIL-AI), Novice champions | -422 | 0 |

Pandamonium's row says nothing about the bot that won the Novice category. Their trained network isn't published, and the rules in the repository fail on every move, so the bot walks forward all match. Turingers and melanie-minions also play without their trained networks.

</details>

<details>
<summary>Commands to repeat the rematch, the arena and the training</summary>

The other teams' code isn't included. [`overflow.py`](improved/overflow.py) and [`arena.py`](improved/arena.py) list the repositories to clone.

```bash
# Play the agent against another team's published bot
python improved/overflow.py improved/agents/ppo_final.npz --repo path/to/til-26-overflow

# Play the arena, then find its most exciting matches
python improved/arena.py qualify --teams path/to/clones
python improved/arena.py final --agent improved/agents/ppo_final.npz --teams path/to/clones \
    --rivals overflow benbotv3 nobrainnohack --out final.json --log final_log.json
python improved/highlight.py rank --final final.json --log final_log.json

# Train the final agent again on a GPU
cd improved/agents
python ../ppo.py --minutes 45 --start copied.npz --foes champion_*.npz --out ../runs/ppo
python ../ppo.py --minutes 50 --start ppo.npz --foes champion_*.npz --out ../runs/ppo_more --seed 2
```

</details>

## Credits

[`til_environment/`](til_environment) is from [til-ai/til-26-ae](https://github.com/til-ai/til-26-ae) by the BrainHack TIL-AI organisers, under the [MIT License](til_environment/LICENSE). A few comments were removed and the code is unchanged.

The rematch and the arena play the bots published by the teams linked above. Thank you to all of them for sharing their work.
