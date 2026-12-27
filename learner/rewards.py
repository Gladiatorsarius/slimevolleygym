"""The reward the agent trains on. This file is yours.

train.py calls compute_reward() once per step and learns from what it returns.
Right now it hands back the game's own reward, unchanged, so the loop runs:
+1 when your opponent loses a life, -1 when you do, 0 on every other step.

What you get at each step:

    obs          12 numbers, your side:
                 [x, y, vx, vy, ball_x, ball_y, ball_vx, ball_vy,
                  opponent_x, opponent_y, opponent_vx, opponent_vy]
                 (always as if you play on the right side of the court)
    action       what you did: [forward, backward, jump], each 0 or 1
    next_obs     the same 12 numbers one step later
    game_reward  +1 / 0 / -1, as the game scored it
    done         True on the last step of the episode
    info         {'ale.lives': your lives left,
                  'ale.otherLives': the opponent's lives left,
                  'state', 'otherState', 'otherObs'}

Return one number. Keep the win/loss score as your measure of whether a change
helped: train.py evaluates that against the built-in bot every few iterations,
and the score is what tells you "better" from "different".
"""

def compute_reward(obs, action, next_obs, game_reward, done, info):
    reward = float(5 * game_reward)
    if obs[4] > 0 and next_obs[4] < 0:
        reward += 0.1
    return reward