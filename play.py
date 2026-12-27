#!/usr/bin/env python3
"""Play SlimeVolley with the arrow keys. You are the right slime.

    python play.py                              # against the built-in baseline bot
    python play.py --bot runs/.../checkpoints/latest.pt   # against your own bot
    python play.py --watch --bot runs/.../checkpoints/latest.pt   # watch your bot play

Left / Right move, Up jumps. The bot plays the left side.
--watch gives your side to the bot as well, so both sides play and there is
nothing to press. It needs --bot.
Needs a display: it opens a window.
"""

import argparse
import time

import numpy as np

import slimevolleygym
from slimevolleygym.slimevolley import BaselinePolicy, SlimeVolleyEnv


def play_game(env, our_action, other_action, slowdown):
    """Play one game on a rendered env and return our score."""
    obs = np.asarray(env.reset(), dtype=np.float64)
    other_obs = obs.copy()
    score = 0
    done = False

    while not done:
        obs, reward, done, info = env.step(np.asarray(our_action(obs)),
                                           other_action(other_obs))
        other_obs = np.asarray(info["otherObs"], dtype=np.float64)
        score += reward
        env.render()
        if slowdown:
            time.sleep(slowdown)

    return score


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", default=None,
                        help="checkpoint of your own agent, e.g. "
                             "runs/<run>/checkpoints/latest.pt")
    parser.add_argument("--watch", action="store_true",
                        help="your --bot plays the built-in bot by itself, no keys")
    parser.add_argument("--games", type=int, default=1,
                        help="--watch: how many games to play (default 1)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--day", action="store_true", help="day colours")
    parser.add_argument("--slowdown", type=float, default=0.02,
                        help="seconds per frame (0 = as fast as the window allows)")
    args = parser.parse_args()

    if args.watch and not args.bot:
        parser.error("--watch needs --bot <checkpoint of your agent>")

    if args.day:
        slimevolleygym.setDayColors()

    baseline = BaselinePolicy()

    def baseline_action(obs):
        return baseline.predict(obs)

    agent_action = None
    if args.bot:
        from learner.ppo import Agent
        agent = Agent.load(args.bot)

        def agent_action(obs):
            action, _, _ = agent.act(obs, deterministic=True)
            return np.asarray(action)

    manual = [0, 0, 0]  # forward, backward, jump

    def manual_action(obs):
        return np.array(manual)

    env = SlimeVolleyEnv()
    if args.seed is not None:
        env.seed(args.seed)
    env.render()

    if args.watch:
        scores = []
        print(f"your bot (right) vs the built-in bot (left), {args.games} game(s)")
        for game in range(1, args.games + 1):
            scores.append(play_game(env, agent_action, baseline_action,
                                    args.slowdown))
            print(f"game {game}: {scores[-1]:+.0f} | mean {np.mean(scores):+.2f} "
                  f"over {len(scores)}", flush=True)
        env.close()
        return

    from pyglet.window import key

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

    env.viewer.window.on_key_press = key_press
    env.viewer.window.on_key_release = key_release

    opponent = agent_action if agent_action else baseline_action
    score = play_game(env, manual_action, opponent, args.slowdown)
    env.close()
    print("your score:", score)


if __name__ == "__main__":
    main()
