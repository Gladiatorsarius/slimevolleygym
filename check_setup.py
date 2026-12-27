#!/usr/bin/env python3
"""Check that the install works, and say which learner files are still empty.

    python check_setup.py
"""

import sys
import time

import numpy as np

import cv2
import gym
import pyglet
import torch

import slimevolleygym
from slimevolleygym.slimevolley import SlimeVolleyEnv

print(f"python  {sys.version.split()[0]}")
print(f"numpy   {np.__version__}")
print(f"gym     {gym.__version__}")
print(f"opencv  {cv2.__version__}")
print(f"pyglet  {pyglet.version}")
print(f"torch   {torch.__version__}  (cuda: {torch.cuda.is_available()})")
print()

failures = []


def check(name, fn):
    try:
        fn()
        print(f"[ok]   {name}")
    except Exception as exc:  # noqa: BLE001 - this is a report, not a test suite
        failures.append(name)
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")


def game_runs():
    env = SlimeVolleyEnv()
    obs = env.reset()
    assert np.shape(obs) == (12,), f"expected 12 numbers, got {np.shape(obs)}"
    steps = 0
    done = False
    started = time.time()
    while steps < 2000 and not done:
        obs, reward, done, info = env.step(env.action_space.sample())
        steps += 1
    rate = steps / (time.time() - started)
    space = env.action_space
    env.close()
    print(f"       {steps} steps, {rate:,.0f} steps/s, "
          f"obs {np.shape(obs)}, actions {space}")


def two_agents():
    env = SlimeVolleyEnv()
    env.reset()
    obs, reward, done, info = env.step(np.array([0, 0, 0]), np.array([1, 0, 1]))
    assert "otherObs" in info, "no otherObs: the self-play step is broken"
    env.close()


def torch_runs():
    net = torch.nn.Linear(12, 3)
    out = net(torch.zeros(4, 12))
    assert tuple(out.shape) == (4, 3), out.shape


def learner_files():
    from learner import rewards
    from learner.actor import build_actor
    from learner.critic import build_critic
    from learner.ppo import Agent  # noqa: F401

    assert callable(rewards.compute_reward)
    empty = []
    try:
        build_actor(12, 3)
    except NotImplementedError:
        empty.append("actor")
    try:
        build_critic(12)
    except NotImplementedError:
        empty.append("critic")
    print("       empty for you: " + (", ".join(empty) if empty else "nothing"))
    if not empty:
        print("       (ppo.py: check yourself that Agent is written)")


check("the game runs headless", game_runs)
check("two agents can play (self-play step)", two_agents)
check("torch works", torch_runs)
check("learner/ imports", learner_files)

print()
if failures:
    print("something is broken: " + ", ".join(failures))
    sys.exit(1)
print("install is fine. Next: python play.py")
