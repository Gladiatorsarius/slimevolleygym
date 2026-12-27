# SlimeVolleyGym: the game, the harness and the learner

Slime Volleyball is a 2D 1v1 game. This repo is
[hardmaru/slimevolleygym](https://github.com/hardmaru/slimevolleygym) (MIT, by David Ha),
installed and wired up to the point where the learning parts are written: the
actor, the critic and a PPO that trains, with every number in them commented.
The reward is still the game's own, and that one is yours to change.

You are the right slime. Left/Right move, Up jumps. Five lives each. The ball
lands on your side and you lose a life, the episode ends when someone is out of
lives or after 3000 steps.

## What is done

| | |
|---|---|
| the game | `slimevolleygym/`, unchanged from upstream |
| play against the built-in bot | `python play.py` (or `test_state.py`, upstream's demo) |
| the training loop | `train.py`: rollout, opponent, logging, checkpoints, evaluation |
| play against your own bot | `python play.py --bot runs/<run>/checkpoints/latest.pt` |
| watch your bot play the built-in bot | `python play.py --watch --bot runs/<run>/checkpoints/latest.pt` |
| install check | `python check_setup.py` |
| reference agents | `eval_agents.py` with the CMA-ES and GA zoo agents |

## What is in `learner/`

| file | what is in it |
|---|---|
| `learner/rewards.py` | `compute_reward(...)`, the reward the agent trains on. **Yours.** It ships as the game's own +1 / -1 so the loop runs. Replace it with your design and watch what changes. |
| `learner/actor.py` | `build_actor()`: the policy network, 12 numbers in, a distribution over the 3 controls out. A 12-64-64 tanh MLP returning three independent Bernoullis. |
| `learner/critic.py` | `build_critic()`: the value network, 12 numbers in, one number out. A 12-64-64 tanh MLP. |
| `learner/ppo.py` | `Agent`: `act()`, `update()`, `save()`, `load()`. Clipped PPO, the settings the game's own script used. |

Each file's docstring states exactly what `train.py` calls, so the harness does
not care how they are written. Every constant in `ppo.py`, `actor.py` and
`critic.py` says what it does and what raising or lowering it changes, so the
settings are yours to pick too. `check_setup.py` tells you which of them are
still empty.

## Install

```bash
git clone https://github.com/Gladiatorsarius/slimevolleygym.git
cd slimevolleygym
./setup.sh
```

Requires [uv](https://docs.astral.sh/uv/). `setup.sh` creates `.venv` on Python
3.12 (uv downloads it if needed), installs `requirements.txt` (numpy, gym
0.25.2, opencv, pyglet, torch 2.5.1 CPU) and runs `check_setup.py`. Then:

```bash
source .venv/bin/activate
```

By hand, if you prefer:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
```

## How to

From the repo root with the venv active:

| what | command |
|---|---|
| train against the built-in bot | `python train.py --opponent baseline --iterations 200` |
| train by self-play | `python train.py --opponent self --iterations 1000` |
| train on several games at once | `python train.py --opponent baseline --iterations 200 --parallel 8` |
| play the game yourself | `python play.py` |
| play against your own bot | `python play.py --bot runs/<run>/checkpoints/latest.pt` |
| watch your bot play the built-in bot | `python play.py --watch --bot runs/<run>/checkpoints/latest.pt` |
| continue a run from a checkpoint | `python train.py --resume runs/<run>/checkpoints/latest.pt` |

`--resume` takes the checkpoint file itself, not the run folder. A run writes
`checkpoints/latest.pt` every `--eval-every` iterations and at the end, and in
self-play it also writes `champion.pt` each time your agent beats the copy it
trains against. `--out runs/<name>` picks the run folder instead of the
timestamp.

`--watch` is your bot on the right and the built-in bot on the left, both
playing by themselves; `--games 10` plays ten games and prints the tally. It
needs `--bot`. To watch training instead, add `--render` to `train.py`.

## Play it

```bash
python play.py                                             # you vs the built-in 2015 bot
python play.py --bot runs/20261227-154500/checkpoints/latest.pt   # you vs your bot
python play.py --watch --bot runs/20261227-154500/checkpoints/latest.pt   # your bot vs the built-in bot
```

Arrow keys, Up jumps, the bot plays the left side. `--watch` gives your side to
the bot as well, so nothing is pressed. It opens a window, so it needs a
display.

## Train

```bash
python train.py --opponent baseline --iterations 200
python train.py --opponent self --iterations 1000
python train.py --opponent baseline --iterations 200 --parallel 8
python train.py --opponent baseline --iterations 5 --render    # watch it play
```

- `--opponent baseline` trains against the fixed built-in bot. Use this while you
  tune rewards: the opponent does not change, so a change in the score is your
  change.
- `--opponent self` is self-play. The opponent is a frozen copy of your agent
  from the start, also when you `--resume`. Every `--eval-every` iterations the
  agent plays `--eval-episodes` games against that copy; above `--promote-above`
  (0.5, half a point per game) the copy is replaced by the agent you have now
  and becomes the new opponent. The built-in bot is only played as a progress
  measure, it never decides a promotion.
- Every iteration collects `--steps` steps (4096) and then calls `agent.update()`.
- `--parallel N` plays N games at once, all feeding the one agent. `--steps`
  stays the total for the iteration and is split over the games, so
  `--parallel 8` is 512 steps in each of 8 games and the agent still trains on
  4096 steps per iteration: the same amount of learning, collected faster. The
  games run on between iterations, so an episode that is still going when an
  iteration ends carries on in the next one instead of being thrown away.
  `--render` draws only the first game. `--parallel 1` is what it was before.
- Why it is faster: the network is handed all the games' observations at once,
  once per step, and a pass through a network this small costs about the same
  for 8 observations as for 1. Measured on a 2-core container, `--parallel 8`
  collects 4096 steps in 0.18s instead of 0.69s (3.8x) against the built-in
  bot, and 0.23s instead of 1.10s (4.8x) in self-play. A whole iteration goes
  from 1.61s to 1.11s (1.5x), because the PPO update is the rest of the time
  and it does not care how the steps were collected. The more games, the more
  of the game time you get back; the update cost per step stays the same.
- Every `--eval-every` iterations it plays `--eval-episodes` games against the
  baseline and saves `checkpoints/latest.pt`.
- Everything lands in `runs/<timestamp>/`: `log.csv` and `checkpoints/`.

The game runs at about 30k steps/s on one core, so your network and update are
usually what set the speed. A million steps is minutes if the update is cheap.

## What the agent sees

12 numbers, always as if you play on the right:

```
[x, y, vx, vy,  ball_x, ball_y, ball_vx, ball_vy,  opponent_x, opponent_y, opponent_vx, opponent_vy]
```

Action: `[forward, backward, jump]`, each 0 or 1.

The game's own reward is +1 when your opponent loses a life, -1 when you do, and
0 on other steps.

## Upstream and what changed

- `docs/upstream-readme.md` and `docs/upstream-training.md` are the original
  documentation, including the tutorial on self-play methods and the scores
  other algorithms reached.
- License: MIT, David Ha, see `LICENSE`.

Changes to the upstream tree, so it runs on a current Python:

- Removed the PPO training scripts, the pretrained PPO zoo models and the
  pixel/Atari demos. They need stable-baselines 2, which does not install on
  Python 3.10, and the PPO here is a plain PyTorch one in `learner/ppo.py`
  anyway. The CMA-ES and GA zoo agents still work.
- `test_state.py` and `eval_agents.py` create the environment directly instead
  of through `gym.make`: gym's wrappers take one action, and self-play steps the
  env with two.
- `slimevolleygym/rendering.py` is gym 0.21's rendering module (MIT, OpenAI),
  vendored because gym removed it after 0.22 and the game's window draws
  through it. `checkRendering()` in `slimevolley.py` imports it from there.
  That and the two lines above are the only changes to the game itself.
- New: `learner/`, `train.py`, `play.py`, `check_setup.py`, `setup.sh`,
  `requirements.txt`.
