"""Your critic (the value network). This file is yours.

train.py builds it once with build_critic(obs_dim) and hands it to your PPO
agent in learner/ppo.py. What the harness needs from it:

    build_critic(12)  -> a torch nn.Module
    module(obs_batch) -> the value of each observation

    obs_batch is float32, shape [B, 12].
    Return shape [B] (or [B, 1] and squeeze in your agent).

It predicts the return the actor is going to get, and your PPO update uses it
for the advantage. Layers and width: up to you.
"""

import math

import torch
import torch.nn as nn

HIDDEN = 64


class Critic(nn.Module):
    """12 -> 64 -> 64 -> 1 tanh MLP, one value per observation."""

    def __init__(self, obs_dim=12, hidden=HIDDEN):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for layer in (self.body[0], self.body[2]):
            nn.init.orthogonal_(layer.weight, math.sqrt(2))  # tanh gain
        nn.init.orthogonal_(self.body[4].weight, 1.0)

    def forward(self, obs):
        return self.body(obs).squeeze(-1)


def build_critic(obs_dim=12):
    return Critic(obs_dim)
