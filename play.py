"""
play.py
-------
Loads the trained Q-table from train.py and watches the agent play
Snake live, with rendering on and epsilon set to 0 (pure exploitation,
no random moves) so you see its best learned behavior.

Usage:
    python play.py
"""

import pickle
from collections import defaultdict

import numpy as np

from agent import QLearningAgent
from snake_game import SnakeGameAI

Q_TABLE_PATH = "trained_q_table.pkl"


def watch_trained_agent(num_games=10, speed=15):
    with open(Q_TABLE_PATH, "rb") as f:
        loaded_q_table = pickle.load(f)

    agent = QLearningAgent()
    agent.q_table = defaultdict(lambda: np.zeros(3), loaded_q_table)
    agent.epsilon = 0.0  # no exploration, only use what it learned

    game = SnakeGameAI(render=True, speed=speed)

    games_played = 0
    while games_played < num_games:
        state = agent.get_state(game)
        action = agent.get_action(state)
        reward, game_over, score = game.play_step(action)

        if game_over:
            print(f"Game {games_played + 1}: Score = {score}")
            game.reset()
            games_played += 1


if __name__ == "__main__":
    watch_trained_agent()
