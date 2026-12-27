"""PPO for SlimeVolley.

train.py builds this as Agent(actor, critic, seed=...) and calls exactly five
things on it:

    act(obs, deterministic=False) -> (action, logprob, value)
    act_batch(obs_batch, deterministic=False) -> (actions, logprobs, values)
    update(batch) -> a dict of numbers to log
    save(path)
    Agent.load(path)

act() is act_batch() with one observation, so there is one implementation of
"what the policy does" and --parallel cannot drift away from a single game.

One update is one pass of the algorithm:

    1. train.py collected a rollout with the current policy (--steps, 4096)
    2. work out how much better each step turned out than the critic expected
       (GAE, computed backwards over the rollout)
    3. normalize those advantages so their spread is 1
    4. EPOCHS passes over the rollout in MINIBATCH-sized chunks: the clipped
       policy loss plus the critic's squared error, Adam
    5. gradients clipped at MAX_GRAD_NORM before each step

Every number below is a knob. The comment on each says what it does and what
raising or lowering it changes, so you can pick a different value on purpose
instead of copying it.

The settings are the game's own PPO script, line for line
(hardmaru/slimevolleygym, training_scripts/train_ppo.py):

    PPO1(MlpPolicy, env, timesteps_per_actorbatch=4096, clip_param=0.2,
         entcoeff=0.0, optim_epochs=10, optim_stepsize=3e-4,
         optim_batchsize=64, gamma=0.99, lam=0.95, schedule='linear')

Two things are not in that script: advantages are normalized, and the
gradients are clipped (both below). That script reached a policy that beats
the built-in bot in 1.27M-3M steps, median about 3M.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from learner.actor import build_actor
from learner.critic import build_critic

# The game's own shape, the same numbers train.py uses: 12 observation
# numbers in, 3 buttons out.
OBS_DIM = 12
N_ACTIONS = 3

# --------------------------------------------------------------------------
# How much one update learns, and how hard
# --------------------------------------------------------------------------

EPOCHS = 10
# How many passes over the same rollout each update makes. Every pass is
# more gradient steps on the same data, so more epochs = more learning per
# step collected (cheaper in game time) but the policy drifts further from
# the one that collected the data, and the clipped ratio stops matching.
# 10 is the usual value. Raising it to 30-50 gets more out of each rollout
# but starts to overfit a single 4096-step sample; lowering it to 1-3 makes
# each update almost a single policy-gradient step and needs far more steps.

MINIBATCH = 256
# How many steps go through the network at once. It changes nothing about the
# maths (the loss is averaged the same way), only speed and the noise in the
# gradient: 64 is small enough to fit any CPU and large enough that the
# gradient is not just one game's noise. Raising it makes each step cheaper
# per sample but noisier per update and eventually too big for memory;
# lowering it makes the gradient noisier and the update slower per sample.
# With 4096 steps this is 64 minibatches per epoch.

LEARNING_RATE = 3e-4
# Adam's step size at the start. 3e-4 is the standard PPO value for a small
# MLP. Raising it (1e-3) learns faster until it doesn't: the policy collapses
# to one action and the score never recovers. Lowering it (1e-4) is safer but
# needs proportionally more steps.

LR_DECAY_STEPS = 20_000_000
# The learning rate falls in a straight line from LEARNING_RATE to 0 over this
# many collected steps, then stays at 0. The end of training is where a fixed
# learning rate hurts most: the policy is good and a 3e-4 step undoes it.
# 3M is the median number of steps the game's own PPO runs needed to beat the
# built-in bot, so by then the rate has reached 0. If you train for longer,
# raise this to your step budget; if you only want a quick look at whether
# learning works, lower it to your budget so the rate actually decays.

GAMMA = 0.99
# The discount: a reward one step later is worth GAMMA times as much as a
# reward now. 0.99 means the agent still cares about roughly the next 100
# steps (1/(1-GAMMA)), which is about one rally. Lower (0.95) makes it short
# sighted and it will trade a lost life for an immediate hit; higher (0.999)
# makes it value far-off points, which here mostly means more variance and
# slower learning, because a point is at most a few hundred steps away.

GAE_LAMBDA = 0.95
# How much GAE trusts the critic's later estimates over the rewards actually
# seen: 1.0 is plain Monte-Carlo returns (unbiased, high variance), 0.0 is
# one-step TD (low variance, biased by the critic's errors). 0.95 is the usual
# middle. Raising it makes the advantages noisier; lowering it makes them
# depend more on a critic that is still bad early in training.

CLIP_RATIO = 0.2
# PPO's leash: a step whose action probability moved by more than a factor of
# 1.2 (or less than 1/1.2) contributes nothing to the policy loss, so one
# update cannot wreck the policy. Raising it (0.3-0.5) allows bigger changes
# per update, which learns faster and then falls off a cliff; lowering it
# (0.1) is very conservative and slow.

ENTROPY_COEF = 0.01
# Weight on the entropy bonus, which pushes the policy away from being
# certain. 0 means no bonus at all: the policy is free to become
# deterministic as soon as it is confident. Raising it (0.01) keeps exploring
# for longer and can rescue a policy that collapsed to one button, at the cost
# of never quite committing to the best action; for this game 0 is fine
# because the Bernoulli head starts near-uniform and the score gives a clear
# signal.

VALUE_COEF = 0.5
# How much the critic's error counts against the policy's in the one loss
# that is optimized. 0.5 is the usual. Raising it makes the critic fit faster
# and can drown the policy gradient; lowering it lets the critic lag, and a
# bad critic means bad advantages, so the policy learns from noise.

MAX_GRAD_NORM = 0.5
# Gradients are rescaled so their total norm is at most this before Adam
# steps. PPO losses can spike on one weird batch (a long rally, a fluke
# point); this caps the damage of a single minibatch. Raising it lets real
# large updates through; lowering it (0.1) makes learning crawl.

NORMALIZE_ADVANTAGE = True
# Rescale the advantages to mean 0 and spread 1 before the epochs. The raw
# size of an advantage depends on the reward scale, and this makes the
# learning rate mean the same thing whatever reward function you write in
# learner/rewards.py. Turn it off and a reward of +1/-1 will produce much
# larger gradients than the defaults are tuned for.

ADV_EPS = 1e-8
# Added to the advantage spread before dividing, so a rollout where every
# step scored the same (all zeros, or a perfect run) cannot divide by zero.

TIME_LIMIT = 3000
# The environment's own step limit (SlimeVolleyEnv.t_limit). An episode that
# ends on this step was cut off, not lost: the game would have gone on, so
# the critic's value of the last state is the right thing to bootstrap with,
# not 0. Change this if you change the game's limit.
# --------------------------------------------------------------------------


def truncated_episode_ends(dones, time_limit=TIME_LIMIT):
    """Where in the batch an episode was cut by the step limit, not lost.

    The batch only says done. train.py resets the game on every done and
    starts every rollout with a reset, so the number of steps since the
    previous done is the length of the episode: one that ends exactly
    time_limit steps after the previous end ran out of time.
    """
    dones = np.asarray(dones, dtype=bool)
    truncated = np.zeros(len(dones), dtype=bool)
    steps_into_episode = 0
    for t, done in enumerate(dones):
        steps_into_episode += 1
        if done:
            truncated[t] = steps_into_episode == time_limit
            steps_into_episode = 0
    return torch.as_tensor(truncated)


def advantages_and_returns(rewards, values, dones, truncated, last_values,
                           segment_starts):
    """GAE backwards over one rollout, and the critic's targets.

    rewards, values, dones, truncated and segment_starts are [T]; last_values
    is one value per segment, the critic's value of the observation after that
    segment's last step.

    A segment is one game's block of steps. train.py collects from one game by
    default, so there is one segment; with --parallel there are several, one
    after another, and the value of a state in one game must never be used as
    the "next state" of a step in another. That is what the segment
    boundaries are for: the last step of a segment is treated as an end, so
    nothing is carried across the join.

    Returns (advantages, returns) as [T] tensors, returns being what the
    critic is trained to predict: the advantage plus the value it had, i.e.
    the discounted return from that step.
    """
    n = rewards.shape[0]
    segment = np.cumsum(np.asarray(segment_starts, dtype=np.int64)) - 1
    end_of_segment = np.zeros(n, dtype=bool)
    end_of_segment[-1] = True
    end_of_segment[:-1] |= segment[1:] != segment[:-1]

    # The value of the state after each step: the critic's value of the next
    # step in the same segment, or the segment's own last observation when
    # this is the last step of the segment.
    next_values = torch.empty(n)
    next_values[:-1] = values[1:]
    next_values[end_of_segment] = last_values[
        torch.as_tensor(segment[end_of_segment])]

    # 0 at a real end of episode: the state after it is worth nothing, so
    # neither the reward nor the advantage carries past it. An episode cut off
    # by the time limit keeps going, which is why it is not a stop.
    not_terminal = torch.ones(n)
    not_terminal[dones & ~truncated] = 0.0

    advantages = torch.zeros(n)
    gae = 0.0
    for t in reversed(range(n)):
        # The last step of a segment is followed by another game's first step,
        # so the advantage accumulated there belongs to that game and is
        # dropped here rather than carried into this one.
        if end_of_segment[t]:
            gae = 0.0
        delta = (rewards[t] + GAMMA * next_values[t] * not_terminal[t]
                 - values[t])
        gae = delta + GAMMA * GAE_LAMBDA * not_terminal[t] * gae
        advantages[t] = gae
    return advantages, advantages + values


class Agent:
    """PPO: a Bernoulli policy, a value critic, and the update between them."""

    def __init__(self, actor, critic, seed=0):
        self.actor = actor
        self.critic = critic
        self.seed = seed
        torch.manual_seed(seed)
        # One optimizer for both networks: they are trained by one loss, so
        # Adam's per-parameter state has to see both. eps stays at Adam's
        # default (1e-8), which only matters for parameters that get no
        # gradient at all.
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=LEARNING_RATE)
        self.steps_seen = 0   # collected steps, drives the learning-rate decay
        self.updates = 0      # update() calls, for the log only

    # -- acting ------------------------------------------------------------

    @torch.no_grad()
    def act_batch(self, obs_batch, deterministic=False):
        """One step for several games at once: (actions, logprobs, values).

        obs_batch is [B, 12] float64 numpy (the env's dtype); the networks are
        float32, so the cast happens here, once, and nowhere else. Returns
        actions as 0/1 numpy [B, 3], logprobs [B] and values [B].

        This exists for --parallel: a pass through a network this small costs
        about the same for one observation as for eight, so the games get
        their actions for the price of one game's worth of work.
        """
        x = torch.as_tensor(np.asarray(obs_batch, dtype=np.float32))
        dist = self.actor(x)
        values = self.critic(x)
        if deterministic:
            # Greedy: each button on if its probability is over a half. The
            # distribution is three independent Bernoullis, so there is no
            # single most-likely action to index - this is the per-button
            # answer, and the one play.py and the evaluation use.
            action = (dist.mean > 0.5).float()
        else:
            action = dist.sample()
        logprob = dist.log_prob(action)
        return action.numpy(), logprob.numpy(), values.numpy()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """One step: (action, logprob, value) for a single 12-number obs."""
        action, logprob, value = self.act_batch(
            np.asarray(obs, dtype=np.float64)[None], deterministic)
        return action[0], float(logprob[0]), float(value[0])

    # -- learning ----------------------------------------------------------

    def update(self, batch):
        """Learn from one rollout collected by train.py. Returns log numbers."""
        obs = torch.as_tensor(np.asarray(batch["obs"], dtype=np.float32))
        actions = torch.as_tensor(np.asarray(batch["actions"], dtype=np.float32))
        old_logprobs = torch.as_tensor(
            np.asarray(batch["logprobs"], dtype=np.float32))
        old_values = torch.as_tensor(np.asarray(batch["values"], dtype=np.float32))
        rewards = torch.as_tensor(np.asarray(batch["rewards"], dtype=np.float32))
        dones = torch.as_tensor(np.asarray(batch["dones"], dtype=np.float32)) > 0.5
        n = rewards.shape[0]

        # One last observation per game, [games, 12]: the state each game's
        # block of steps ends in, which is what its last step bootstraps from.
        last_obs = torch.as_tensor(np.asarray(batch["last_obs"], dtype=np.float32))
        if last_obs.ndim == 1:
            last_obs = last_obs.unsqueeze(0)
        with torch.no_grad():
            last_values = self.critic(last_obs)

        # Where the episode ran out of steps rather than being lost, and where
        # one game's block of steps ends and the next begins, then the
        # advantages: for each step, how much better the reward plus the value
        # of the next state turned out than the critic said it would be.
        if "truncated" in batch:
            truncated = torch.as_tensor(
                np.asarray(batch["truncated"], dtype=bool))
        else:
            truncated = truncated_episode_ends(dones)
        if "reset" in batch:
            segment_starts = np.asarray(batch["reset"], dtype=bool)
        else:
            segment_starts = np.zeros(n, dtype=bool)
            segment_starts[0] = True
        advantages, returns = advantages_and_returns(
            rewards, old_values, dones, truncated, last_values, segment_starts)

        if NORMALIZE_ADVANTAGE:
            advantages = (advantages - advantages.mean()) / (
                advantages.std() + ADV_EPS)

        # The learning rate for this update, on the straight line down to 0.
        progress = min(1.0, self.steps_seen / LR_DECAY_STEPS)
        learning_rate = LEARNING_RATE * (1.0 - progress)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

        parameters = list(self.actor.parameters()) + list(self.critic.parameters())
        batch_size = min(MINIBATCH, n)
        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
                  "approx_kl": 0.0, "clip_fraction": 0.0}
        chunks = 0

        for _ in range(EPOCHS):
            order = torch.randperm(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]

                dist = self.actor(obs[idx])
                new_logprobs = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()
                values = self.critic(obs[idx])

                # How much more likely the actions are now than when they
                # were taken. The clip keeps that factor inside [0.8, 1.2].
                ratio = torch.exp(new_logprobs - old_logprobs[idx])
                clipped = torch.clamp(ratio, 1.0 - CLIP_RATIO, 1.0 + CLIP_RATIO)
                policy_loss = -torch.min(ratio * advantages[idx],
                                         clipped * advantages[idx]).mean()
                value_loss = ((values - returns[idx]) ** 2).mean()
                loss = (policy_loss + VALUE_COEF * value_loss
                        - ENTROPY_COEF * entropy)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM)
                self.optimizer.step()

                totals["policy_loss"] += float(policy_loss)
                totals["value_loss"] += float(value_loss)
                totals["entropy"] += float(entropy)
                # KL and clip fraction are diagnostics, not part of the loss:
                # KL around 0.01 and clip fraction under ~0.2 means the update
                # stayed inside the leash; much higher means CLIP_RATIO is
                # doing a lot of work.
                totals["approx_kl"] += float((old_logprobs[idx] - new_logprobs).mean())
                totals["clip_fraction"] += float(
                    ((ratio - 1.0).abs() > CLIP_RATIO).float().mean())
                chunks += 1

        self.steps_seen += n
        self.updates += 1

        with torch.no_grad():
            values = self.critic(obs)
            # 1.0 when the critic explains the returns exactly, 0 when it is
            # no better than guessing their mean, negative when worse.
            variance = float(torch.var(returns))
            explained = (1.0 - float(torch.var(returns - values)) / variance
                         if variance > 0 else 0.0)

        metrics = {name: value / chunks for name, value in totals.items()}
        metrics["explained_variance"] = explained
        metrics["learning_rate"] = learning_rate
        return metrics

    # -- checkpoints -------------------------------------------------------

    def save(self, path):
        """Everything a later run needs: both networks, Adam, the step count."""
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "obs_dim": OBS_DIM,
            "n_actions": N_ACTIONS,
            "seed": self.seed,
            "steps_seen": self.steps_seen,
            "updates": self.updates,
        }, path)

    @classmethod
    def load(cls, path):
        """Rebuild an agent from save(). play.py and --resume both use this."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        actor = build_actor(checkpoint.get("obs_dim", OBS_DIM),
                            checkpoint.get("n_actions", N_ACTIONS))
        critic = build_critic(checkpoint.get("obs_dim", OBS_DIM))
        agent = cls(actor, critic, seed=checkpoint.get("seed", 0))
        agent.actor.load_state_dict(checkpoint["actor"])
        agent.critic.load_state_dict(checkpoint["critic"])
        if "optimizer" in checkpoint:
            agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.steps_seen = checkpoint.get("steps_seen", 0)
        agent.updates = checkpoint.get("updates", 0)
        return agent
