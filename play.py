#!/usr/bin/env python3
"""Play SlimeVolley with the arrow keys. You are the right slime.

    python play.py                              # against the built-in baseline bot
    python play.py --bot runs/.../checkpoints/latest.pt   # against your own bot

Left / Right move, Up jumps. The bot plays the left side.
Needs a display: it opens a window.
"""

import argparse
import time

import numpy as np

import slimevolleygym
from slimevolleygym.slimevolley import BaselinePolicy, SlimeVolleyEnv


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", default=None,
                        help="checkpoint of your own agent (learner/ has to be written)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--day", action="store_true", help="day colours")
    parser.add_argument("--slowdown", type=float, default=0.02,
                        help="seconds per frame (0 = as fast as the window allows)")
    args = parser.parse_args()

    if args.day:
        slimevolleygym.setDayColors()

    if args.bot:
        from learner.ppo import Agent
        agent = Agent.load(args.bot)

        def bot_action(obs):
            action, _, _ = agent.act(obs, deterministic=True)
            return np.asarray(action)
    else:
        baseline = BaselinePolicy()

        def bot_action(obs):
            return baseline.predict(obs)

    from pyglet.window import key

    manual = [0, 0, 0]  # forward, backward, jump

    def key_press(k, mod):
        if k == key.LEFT:
            manual[0] = 1
        if k == key.RIGHT:
            manual[1] = 1
        if k == key.UP:
            manual[2] = 1

    def key_release(k, mod):
        if k == key.LEFT:
            manual[0] = 0
        if k == key.RIGHT:
            manual[1] = 0
        if k == key.UP:
            manual[2] = 0

    env = SlimeVolleyEnv()
    if args.seed is not None:
        env.seed(args.seed)
    env.render()
    env.viewer.window.on_key_press = key_press
    env.viewer.window.on_key_release = key_release

    obs = np.asarray(env.reset(), dtype=np.float64)
    other_obs = obs.copy()
    score = 0
    done = False

    while not done:
        obs, reward, done, info = env.step(np.array(manual), bot_action(other_obs))
        other_obs = np.asarray(info["otherObs"], dtype=np.float64)
        score += reward
        env.render()
        if args.slowdown:
            time.sleep(args.slowdown)

    env.close()
    print("your score:", score)


if __name__ == "__main__":
    main()
