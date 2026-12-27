"""Your PPO. This file is yours.

train.py builds it as Agent(actor, critic, seed=...) and calls exactly four
things on it. Everything else - the game, the rollout, the opponent, logging,
checkpoints, evaluation - is already done around it.

    act(obs, deterministic=False) -> (action, logprob, value)

        One step of acting. obs is a numpy array of 12 floats.
        action   a length-3 array of 0/1 that the env accepts
        logprob  float, the log-probability of that action under the actor
        value    float, the critic's value of that observation
        With deterministic=True, take the most likely action instead of
        sampling (train.py uses that for evaluation and for your bot in play.py).

    update(batch) -> dict

        Learn from what train.py collected. batch is a dict of numpy arrays:

            obs       [T, 12]   observations
            actions   [T, 3]    actions taken
            logprobs  [T]       log-probabilities at the time
            values    [T]       critic values at the time
            rewards   [T]       the reward from learner/rewards.py
            dones     [T]       True where the episode ended
            next_obs  [T, 12]   the observation after each step
            last_obs  [12]      the observation after the last step
                                (bootstrap the value of the tail with this)

        Return a dict of numbers to log, e.g. {"loss": ..., "entropy": ...}.
        T is --steps (4096 by default), so a few PPO epochs over it per call
        is normal.

    save(path)

        Write a checkpoint with torch.save.

    Agent.load(path)   (classmethod)

        Rebuild the agent from a checkpoint. play.py uses this to load your
        bot, so it has to restore the actor (and anything else act() needs).

Hyperparameters, normalisation, epochs, clipping, batching: all yours.
"""

import torch


class Agent:
    def __init__(self, actor, critic, seed=0):
        raise NotImplementedError("write your PPO agent in learner/ppo.py")

    def act(self, obs, deterministic=False):
        raise NotImplementedError

    def update(self, batch):
        raise NotImplementedError

    def save(self, path):
        raise NotImplementedError

    @classmethod
    def load(cls, path):
        raise NotImplementedError
