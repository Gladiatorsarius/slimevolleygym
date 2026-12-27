"""The actor (the policy): 12 numbers in, a distribution over the 3 buttons.

train.py builds it once with build_actor(obs_dim, n_actions) and hands it to
the PPO agent in learner/ppo.py. What the harness needs from it:

    build_actor(12, 3) -> a torch nn.Module
    module(obs_batch)  -> a distribution over the action

    obs_batch is float32, shape [B, 12].
    The action is [forward, backward, jump], each 0 or 1, so a distribution
    whose sample() gives a [B, 3] tensor of 0/1 and whose log_prob(action)
    gives [B] is the shape that fits (torch.distributions.Independent of
    three Bernoullis, for example). A Categorical over the 8 combinations
    works too if your agent decodes the index.

Every number in here is explained below, including what changing it does.
"""

import math

import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Independent

HIDDEN = 64
# Width of both hidden layers. 64 is small on purpose: the input is 12
# numbers and the game is one 2D court, so the useful function is simple, and
# this size (5,187 parameters in total) trains in minutes on one CPU, which is
# what the game's own runs used. The 2015 bot that ships with the game has
# 120 parameters in total, so 64 is already far more capacity than the
# opponent needs.
# Raising it (128, 256) gives the policy more to work with - useful once the
# reward function asks for something subtle - but every step costs more, it
# needs more samples before it generalizes, and against a fixed bot it mostly
# learns to imitate that bot faster rather than play better. Lowering it (32,
# 16) makes training cheaper and can be enough for a first signal, but the
# policy saturates: it cannot represent "jump only when the ball is falling on
# my side and I am not already under it".


class Actor(nn.Module):
    """12 -> 64 -> 64 -> 3 tanh MLP, one Bernoulli per control."""

    def __init__(self, obs_dim=12, n_actions=3, hidden=HIDDEN):
        # obs_dim=12 is what the game gives: your x, y, vx, vy, the ball's x,
        # y, vx, vy, and the opponent's x, y, vx, vy, always from your side of
        # the court. n_actions=3 is forward, backward, jump.
        super().__init__()
        self.body = nn.Sequential(
            # tanh, not ReLU: the observations arrive divided by 10, so they
            # are roughly in [-1, 1] already, and tanh keeps every layer in
            # that same range, which keeps the first updates gentle. ReLU
            # works too but lets activations grow with depth, and with a
            # 2-layer net the difference is small either way. The game's own
            # scripts use tanh.
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.logits = nn.Linear(hidden, n_actions)
        # Orthogonal initialization, gain sqrt(2) on the two tanh layers:
        # the starting weights are random but not arbitrary. sqrt(2) is the
        # gain that keeps the size of the signal roughly constant through a
        # tanh layer, so the last hidden layer still sees numbers of order 1
        # instead of collapsing toward 0 (much smaller gain: the network
        # starts nearly dead and learns slowly) or saturating tanh at +-1
        # (much larger gain: gradients through it are ~0 and nothing learns).
        for layer in (self.body[0], self.body[2]):
            nn.init.orthogonal_(layer.weight, math.sqrt(2))  # tanh gain
        # Small policy head (gain 0.01): the starting logits are all near 0,
        # so every button starts at about probability 0.5 - a near-uniform
        # policy, which is what PPO wants to start from, because the first
        # update then has real exploration to learn from and the probability
        # ratio starts at exactly 1. With the usual gain of 1 the head would
        # start with random strong preferences (some buttons near 0 or 1),
        # so the first updates would be spent unlearning a random policy, and
        # a button that starts at 0.99 gives almost no gradient.
        nn.init.orthogonal_(self.logits.weight, 0.01)

    def forward(self, obs):
        # Independent(..., 1) makes the last dimension (the 3 buttons) one
        # event. That is what the harness needs: log_prob(action) then returns
        # one number per sample - the sum of the three buttons' log
        # probabilities - and entropy() sums the three as well. Without it you
        # would get [B, 3] log-probabilities and PPO's ratio would be wrong.
        return Independent(Bernoulli(logits=self.logits(self.body(obs))), 1)


def build_actor(obs_dim=12, n_actions=3):
    return Actor(obs_dim, n_actions)
