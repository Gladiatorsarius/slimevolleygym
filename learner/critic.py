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

import torch
import torch.nn as nn


def build_critic(obs_dim=12):
    raise NotImplementedError("write your critic in learner/critic.py")
