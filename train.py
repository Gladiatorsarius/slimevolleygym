#!/usr/bin/env python3
"""Self-play training loop for SlimeVolley.

Done for you: the game, the environment, the opponent, the rollout, the
logging, the checkpoints and the evaluation.
Yours: the four files in learner/ (rewards, actor, critic, ppo).

    python train.py --opponent baseline --iterations 200
    python train.py --opponent self --iterations 1000
    python train.py --opponent baseline --iterations 200 --parallel 8
    python train.py --opponent baseline --iterations 5 --render
"""

from __future__ import annotations

import argparse
import collections
import copy
import csv
import os
import time

import numpy as np
import torch

from slimevolleygym.slimevolley import BaselinePolicy, SlimeVolleyEnv
from learner import rewards
from learner.actor import build_actor
from learner.critic import build_critic
from learner.ppo import Agent

OBS_DIM = 12
N_ACTIONS = 3


class RandomOpponent:
    """Uniform random actions. Self-play starts from here."""

    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)

    def act(self, obs):
        return self.rng.randint(0, 2, size=N_ACTIONS)

    def act_batch(self, obs_batch):
        """The same, for every game at once: one row of 0/1 per game."""
        return self.rng.randint(0, 2, size=(len(obs_batch), N_ACTIONS))


class BaselineOpponent:
    """The 2015 baseline bot that ships with the game."""

    def __init__(self):
        self.policy = BaselinePolicy()

    def act(self, obs):
        return self.policy.predict(obs)


class FrozenAgentOpponent:
    """A frozen copy of your agent: the opponent in self-play.

    It plays by sampling, like the agent itself, so it is not a fixed target
    that can be memorised. Nothing trains it; it is replaced only when the
    agent beats it.
    """

    def __init__(self, agent):
        self.agent = copy.deepcopy(agent)

    def act(self, obs):
        action, _, _ = self.agent.act(obs)
        return np.asarray(action)

    def act_batch(self, obs_batch):
        action, _, _ = self.agent.act_batch(obs_batch)
        return action


class Opponents:
    """All the games' opponents, asked for their actions together.

    The built-in bot is a tiny recurrent network: its own last outputs are
    part of its next input, so it carries memory from step to step. Two games
    sharing one copy would write over each other's memory, so `baseline` gets
    one policy per game. The random and self-play opponents keep no state
    between steps, so one of them serves every game, and for self-play that
    means one network pass for all the games instead of one pass each.
    """

    def __init__(self, name, seed, agent, count):
        self.name = name
        if name == "baseline":
            self.policies = [BaselineOpponent() for _ in range(count)]
        elif name == "random":
            self.opponent = RandomOpponent(seed)
        else:  # "self": a copy of the agent, shared by every game
            self.opponent = FrozenAgentOpponent(agent)

    def act(self, other_obs):
        """One action per game, for the observations the games are in now."""
        if self.name == "baseline":
            return np.stack([policy.act(obs)
                             for policy, obs in zip(self.policies, other_obs)])
        return self.opponent.act_batch(other_obs)


class Game:
    """One running game, kept from one iteration to the next.

    A game owns its environment, the two observations (yours and your
    opponent's) and the episode it is in the middle of. Keeping the games
    between iterations means an episode that is still going when an iteration
    ends carries on in the next one, instead of being thrown away and started
    again - which with several games would throw away most of what they had
    played.
    """

    def __init__(self, seed):
        self.env = SlimeVolleyEnv()
        self.env.seed(seed)
        self.obs = np.asarray(self.env.reset(), dtype=np.float64)
        self.other_obs = self.obs.copy()
        self.episode_return = 0.0
        self.episode_score = 0.0


BATCH_KEYS = ("obs", "actions", "logprobs", "values", "rewards", "dones",
              "next_obs", "truncated")


def collect(agent, opponents, games, steps, render=False):
    """Play `steps` steps in every game; return (batch, finished episodes).

    The network is handed all the games' observations at once, once per step,
    which is what makes several games cheaper than playing them one after
    another: the cost of a pass through a 12-64-64 network is mostly the call
    itself, so one pass over 8 games costs barely more than one game.

    The batch comes back one game after another, not step by step. `reset`
    marks the first step of each game's block, `last_obs` holds each game's
    observation after its last step, and `truncated` marks the episodes that
    ran into the game's step limit, so the update can treat each game as its
    own stream of steps and keep the advantages of one game out of another.
    """
    n = len(games)
    collected = [{k: [] for k in BATCH_KEYS} for _ in range(n)]
    reset = np.zeros((n, steps), dtype=bool)
    reset[:, 0] = True
    episodes = []

    for _ in range(steps):
        obs = np.stack([game.obs for game in games])
        other_obs = np.stack([game.other_obs for game in games])
        other_actions = opponents.act(other_obs)
        actions, logprobs, values = agent.act_batch(obs)

        for i, game in enumerate(games):
            action = actions[i]
            next_obs, game_reward, done, info = game.env.step(
                action, other_actions[i])
            next_obs = np.asarray(next_obs, dtype=np.float64)

            reward = float(rewards.compute_reward(game.obs, action, next_obs,
                                                  game_reward, done, info))
            row = collected[i]
            row["obs"].append(game.obs)
            row["actions"].append(action)
            row["logprobs"].append(float(logprobs[i]))
            row["values"].append(float(values[i]))
            row["rewards"].append(reward)
            row["dones"].append(bool(done))
            row["next_obs"].append(next_obs)
            # An episode that ends on the step limit was cut off, not lost:
            # both sides still have lives. The update bootstraps the critic on
            # those ends instead of treating them as worth nothing.
            row["truncated"].append(bool(done and info["ale.lives"] > 0
                                         and info["ale.otherLives"] > 0))

            game.episode_return += reward
            game.episode_score += game_reward

            if render and i == 0:
                game.env.render()

            game.obs = next_obs
            game.other_obs = np.asarray(info["otherObs"], dtype=np.float64)

            if done:
                episodes.append({"return": game.episode_return,
                                 "score": game.episode_score})
                game.episode_return = 0.0
                game.episode_score = 0.0
                game.obs = np.asarray(game.env.reset(), dtype=np.float64)
                game.other_obs = game.obs.copy()

    batch = {k: np.concatenate([np.asarray(row[k]) for row in collected])
             for k in BATCH_KEYS}
    batch["reset"] = reset.reshape(-1)
    batch["last_obs"] = np.stack([game.obs for game in games])
    return batch, episodes


def evaluate(agent, episodes, seed):
    """Play `episodes` games against the built-in baseline bot."""
    env = SlimeVolleyEnv()
    env.seed(seed)
    baseline = BaselinePolicy()
    scores = []

    for _ in range(episodes):
        obs = np.asarray(env.reset(), dtype=np.float64)
        other_obs = obs.copy()
        total = 0.0
        done = False
        while not done:
            action, _, _ = agent.act(obs, deterministic=True)
            obs, reward, done, info = env.step(np.asarray(action),
                                               baseline.predict(other_obs))
            other_obs = np.asarray(info["otherObs"], dtype=np.float64)
            total += reward
        scores.append(total)

    env.close()
    return float(np.mean(scores)), float(np.std(scores))


def evaluate_against(agent, opponent, episodes, seed):
    """Play `episodes` games against `opponent`, both sides sampling.

    This is the self-play promotion test: the agent has to beat the copy it is
    training against, not the built-in bot.
    """
    env = SlimeVolleyEnv()
    env.seed(seed)
    scores = []

    for _ in range(episodes):
        obs = np.asarray(env.reset(), dtype=np.float64)
        other_obs = obs.copy()
        total = 0.0
        done = False
        while not done:
            action, _, _ = agent.act(obs)
            obs, reward, done, info = env.step(np.asarray(action),
                                               opponent.act(other_obs))
            other_obs = np.asarray(info["otherObs"], dtype=np.float64)
            total += reward
        scores.append(total)

    env.close()
    return float(np.mean(scores)), float(np.std(scores))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--opponent", choices=["baseline", "self", "random"],
                        default="baseline")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--steps", type=int, default=4096,
                        help="steps collected per iteration, all games together")
    parser.add_argument("--parallel", type=int, default=1, metavar="N",
                        help="play N games at once, all feeding the one agent "
                             "(--steps is split over them)")
    parser.add_argument("--eval-every", type=int, default=5,
                        help="evaluate every N iterations (0 = never)")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--promote-above", type=float, default=0.5,
                        help="self-play: mean score against your copy needed to "
                             "replace it (0.5 = half a point per game)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", default=None,
                        help="run directory (default runs/<timestamp>)")
    parser.add_argument("--resume", default=None, help="checkpoint to continue from")
    parser.add_argument("--render", action="store_true",
                        help="watch it play (only the first game with --parallel)")
    args = parser.parse_args()

    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    if args.steps < args.parallel:
        parser.error("--steps must be at least --parallel: it is the total "
                     "collected per iteration, split over the games")
    steps_per_game = args.steps // args.parallel
    iteration_steps = steps_per_game * args.parallel

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_dir = args.out or os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.csv")

    games = [Game(args.seed + i) for i in range(args.parallel)]

    if args.resume:
        agent = Agent.load(args.resume)
    else:
        agent = Agent(build_actor(OBS_DIM, N_ACTIONS), build_critic(OBS_DIM),
                      seed=args.seed)

    opponents = Opponents(args.opponent, args.seed, agent, args.parallel)

    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["iteration", "steps", "steps_per_second", "train_return",
                     "train_score", "episodes", "eval_mean", "eval_std",
                     "eval_copy_mean", "eval_copy_std", "promoted"])

    print(f"run directory: {run_dir}")
    print(f"opponent: {args.opponent}")
    if args.parallel > 1:
        print(f"games at once: {args.parallel} "
              f"({steps_per_game} steps each per iteration)")
        if iteration_steps != args.steps:
            print(f"note: {args.steps} steps do not split evenly over "
                  f"{args.parallel} games, collecting {iteration_steps}")
    total_steps = 0
    recent = collections.deque(maxlen=20)
    best_eval_mean = float("-inf")

    for iteration in range(1, args.iterations + 1):
        started = time.time()
        batch, episodes = collect(agent, opponents, games, steps_per_game,
                                  render=args.render)
        metrics = agent.update(batch) or {}
        elapsed = time.time() - started
        total_steps += iteration_steps
        recent.extend(episodes)

        line = f"it {iteration:4d} | {total_steps:9d} steps | {iteration_steps / elapsed:7.0f} steps/s"
        if recent:
            mean_return = float(np.mean([e["return"] for e in recent]))
            mean_score = float(np.mean([e["score"] for e in recent]))
            line += (f" | train return {mean_return:+.2f} | "
                     f"train score {mean_score:+.2f} (last {len(recent)} games)")
        else:
            line += " | no game finished yet"
        extra = " ".join(f"{k} {v:.3f}" for k, v in metrics.items()
                         if isinstance(v, (int, float)))
        if extra:
            line += " | " + extra
        print(line, flush=True)

        eval_mean = eval_std = float("nan")
        copy_mean = copy_std = float("nan")
        promoted = 0
        if args.eval_every and iteration % args.eval_every == 0:
            eval_mean, eval_std = evaluate(agent, args.eval_episodes,
                                           args.seed + iteration)
            print(f"         vs the built-in bot: {eval_mean:+.2f} "
                  f"+- {eval_std:.2f} over {args.eval_episodes} games "
                  f"(progress only)", flush=True)
            if eval_mean > best_eval_mean:
                best_eval_mean = eval_mean
                agent.save(os.path.join(ckpt_dir, "best.pt"))
                print(f"         new run best: {best_eval_mean:+.2f}; saved best.pt",
                      flush=True)
            if args.opponent == "self":
                copy_mean, copy_std = evaluate_against(
                    agent, opponents.opponent, args.eval_episodes,
                    args.seed + iteration + 1)
                print(f"         vs your copy:        {copy_mean:+.2f} "
                      f"+- {copy_std:.2f} over {args.eval_episodes} games",
                      flush=True)
                if copy_mean > args.promote_above:
                    agent.save(os.path.join(ckpt_dir, "champion.pt"))
                    opponents = Opponents("self", args.seed, agent,
                                          args.parallel)
                    promoted = 1
                    print("         you beat your copy: it is replaced by the "
                          "agent you have now", flush=True)
            agent.save(os.path.join(ckpt_dir, "latest.pt"))

        writer.writerow([iteration, total_steps, round(iteration_steps / elapsed, 1),
                         round(float(np.mean([e["return"] for e in recent])), 4) if recent else "",
                         round(float(np.mean([e["score"] for e in recent])), 4) if recent else "",
                         len(episodes), eval_mean, eval_std, copy_mean, copy_std,
                         promoted])
        log.flush()

    agent.save(os.path.join(ckpt_dir, "latest.pt"))
    log.close()
    for game in games:
        game.env.close()
    print(f"done. checkpoints and log in {run_dir}")


if __name__ == "__main__":
    main()
