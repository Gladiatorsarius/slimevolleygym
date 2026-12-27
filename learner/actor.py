"""Your actor (the policy). This file is yours.

train.py builds it once with build_actor(obs_dim, n_actions) and hands it to
your PPO agent in learner/ppo.py. What the harness needs from it:

    build_actor(12, 3) -> a torch nn.Module
    module(obs_batch)  -> a distribution over the action

    obs_batch is float32, shape [B, 12].
    The action is [forward, backward, jump], each 0 or 1, so a distribution
    whose sample() gives a [B, 3] tensor of 0/1 and whose log_prob(action)
    gives [B] is the shape that fits (torch.distributions.Independent of
    three Bernoullis, for example). A Categorical over the 8 combinations
    works too if your agent decodes the index.

Layers, width, activation: up to you. 12 numbers in is a small input; the
baseline bot that ships with the game has 120 parameters in total.
"""

import math

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Independent

HIDDEN = 64


class Actor(nn.Module):
    """12 -> 64 -> 64 -> 3 tanh MLP, one Bernoulli per control."""

    def __init__(self, obs_dim=12, n_actions=3, hidden=HIDDEN):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.logits = nn.Linear(hidden, n_actions)
        for layer in (self.body[0], self.body[2]):
            nn.init.orthogonal_(layer.weight, math.sqrt(2))  # tanh gain
        # Small policy head: PPO starts from near-uniform actions instead of
        # saturated ones.
        nn.init.orthogonal_(self.logits.weight, 0.01)

    def forward(self, obs):
        return Independent(Bernoulli(logits=self.logits(self.body(obs))), 1)


def build_actor(obs_dim=12, n_actions=3):
    return Actor(obs_dim, n_actions)
