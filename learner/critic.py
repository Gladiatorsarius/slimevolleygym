"""The critic (the value network): 12 numbers in, one number out.

train.py builds it once with build_critic(obs_dim) and hands it to the PPO
agent in learner/ppo.py. What the harness needs from it:

    build_critic(12)  -> a torch nn.Module
    module(obs_batch) -> the value of each observation

    obs_batch is float32, shape [B, 12].
    Return shape [B] (or [B, 1] and squeeze in your agent).

It predicts the return the actor is going to get from here on, and the PPO
update uses it twice: as the baseline that turns rewards into advantages, and
as the value of the last state when an episode is cut off by the time limit.
A critic that is wrong by a constant does no harm (advantages are normalized),
one that is wrong by a lot makes the policy learn from noise.

Every number in here is explained below, including what changing it does.
"""

import math

import torch
import torch.nn as nn

HIDDEN = 64
# Same width as the actor, for the same reason: 12 inputs, a simple game, and
# a size that trains in minutes on a CPU (5,057 parameters here).
# The critic is often given a *bigger* net than the policy in other projects,
# because its job - predicting a return that depends on the opponent - is
# noisier than choosing a button. Here the opponent is either a fixed bot or
# a frozen copy of the actor, so the same size is enough.
# Raising it makes the critic fit the returns faster early on and track the
# moving target in self-play better, at the cost of speed; lowering it makes
# the value estimates lag, which shows up as a low explained_variance in
# update()'s log and as noisier advantages.


class Critic(nn.Module):
    """12 -> 64 -> 64 -> 1 tanh MLP, one value per observation."""

    def __init__(self, obs_dim=12, hidden=HIDDEN):
        # obs_dim=12 is the same observation the actor gets. The value has to
        # be a prediction for the same state the policy acts on, so the two
        # networks always take the same input.
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # sqrt(2) orthogonal gain on the tanh layers: the same reasoning as in
        # the actor - keep the signal of order 1 through the tanh, so the
        # value head does not start saturated or dead.
        for layer in (self.body[0], self.body[2]):
            nn.init.orthogonal_(layer.weight, math.sqrt(2))  # tanh gain
        # Gain 1.0 on the value head, unlike the actor's 0.01: the critic's
        # output is a return in reward units (a game is worth a few points),
        # not a probability. A smaller gain would start the critic at ~0 for
        # every state - which is not wrong, returns average around 0 - but it
        # would then need many updates just to reach the right scale, and
        # until it does the advantages are dominated by that error.
        nn.init.orthogonal_(self.body[4].weight, 1.0)

    def forward(self, obs):
        # [B, 1] -> [B]: the harness and the PPO update both want one number
        # per observation.
        return self.body(obs).squeeze(-1)


def build_critic(obs_dim=12):
    return Critic(obs_dim)
