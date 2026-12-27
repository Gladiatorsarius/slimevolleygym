#!/usr/bin/env python3
"""Self-play training loop for SlimeVolley.

Done for you: the game, the environment, the opponent, the rollout, the
logging, the checkpoints and the evaluation.
Yours: the four files in learner/ (rewards, actor, critic, ppo).

    python train.py --opponent baseline --iterations 200
    python train.py --opponent self --iterations 1000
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


def make_opponent(name, seed, agent):
    if name == "random":
        return RandomOpponent(seed)
    if name == "baseline":
        return BaselineOpponent()
    return FrozenAgentOpponent(agent)  # "self": a copy of the agent


def collect(agent, opponent, env, steps, render=False):
    """Play `steps` steps and return (batch, finished episodes)."""
    obs = np.asarray(env.reset(), dtype=np.float64)
    other_obs = obs.copy()

    batch = {k: [] for k in ("obs", "actions", "logprobs", "values",
                             "rewards", "dones", "next_obs")}
    episode_return = 0.0
    episode_score = 0.0
    returns, scores = [], []

    for _ in range(steps):
        other_action = opponent.act(other_obs)
        action, logprob, value = agent.act(obs)
        action = np.asarray(action)
        next_obs, game_reward, done, info = env.step(action, other_action)
        next_obs = np.asarray(next_obs, dtype=np.float64)

        reward = float(rewards.compute_reward(obs, action, next_obs,
                                              game_reward, done, info))

        batch["obs"].append(obs)
        batch["actions"].append(action)
        batch["logprobs"].append(float(logprob))
        batch["values"].append(float(value))
        batch["rewards"].append(reward)
        batch["dones"].append(bool(done))
        batch["next_obs"].append(next_obs)

        episode_return += reward
        episode_score += game_reward

        if render:
            env.render()

        obs = next_obs
        other_obs = np.asarray(info["otherObs"], dtype=np.float64)

        if done:
            returns.append(episode_return)
            scores.append(episode_score)
            episode_return = 0.0
            episode_score = 0.0
            obs = np.asarray(env.reset(), dtype=np.float64)
            other_obs = obs.copy()

    for k in batch:
        batch[k] = np.asarray(batch[k])
    batch["last_obs"] = obs

    episodes = [{"return": r, "score": s} for r, s in zip(returns, scores)]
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
                        help="steps collected per iteration")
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
    parser.add_argument("--render", action="store_true", help="watch it play")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_dir = args.out or os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.csv")

    env = SlimeVolleyEnv()
    env.seed(args.seed)

    if args.resume:
        agent = Agent.load(args.resume)
    else:
        agent = Agent(build_actor(OBS_DIM, N_ACTIONS), build_critic(OBS_DIM),
                      seed=args.seed)

    opponent = make_opponent(args.opponent, args.seed, agent)

    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["iteration", "steps", "steps_per_second", "train_return",
                     "train_score", "episodes", "eval_mean", "eval_std",
                     "eval_copy_mean", "eval_copy_std", "promoted"])

    print(f"run directory: {run_dir}")
    print(f"opponent: {args.opponent}")
    total_steps = 0
    recent = collections.deque(maxlen=20)

    for iteration in range(1, args.iterations + 1):
        started = time.time()
        batch, episodes = collect(agent, opponent, env, args.steps,
                                  render=args.render)
        metrics = agent.update(batch) or {}
        elapsed = time.time() - started
        total_steps += args.steps
        recent.extend(episodes)

        line = f"it {iteration:4d} | {total_steps:9d} steps | {args.steps / elapsed:7.0f} steps/s"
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
            if args.opponent == "self":
                copy_mean, copy_std = evaluate_against(
                    agent, opponent, args.eval_episodes,
                    args.seed + iteration + 1)
                print(f"         vs your copy:        {copy_mean:+.2f} "
                      f"+- {copy_std:.2f} over {args.eval_episodes} games",
                      flush=True)
                if copy_mean > args.promote_above:
                    agent.save(os.path.join(ckpt_dir, "champion.pt"))
                    opponent = FrozenAgentOpponent(agent)
                    promoted = 1
                    print("         you beat your copy: it is replaced by the "
                          "agent you have now", flush=True)
            agent.save(os.path.join(ckpt_dir, "latest.pt"))

        writer.writerow([iteration, total_steps, round(args.steps / elapsed, 1),
                         round(float(np.mean([e["return"] for e in recent])), 4) if recent else "",
                         round(float(np.mean([e["score"] for e in recent])), 4) if recent else "",
                         len(episodes), eval_mean, eval_std, copy_mean, copy_std,
                         promoted])
        log.flush()

    agent.save(os.path.join(ckpt_dir, "latest.pt"))
    log.close()
    env.close()
    print(f"done. checkpoints and log in {run_dir}")


if __name__ == "__main__":
    main()
