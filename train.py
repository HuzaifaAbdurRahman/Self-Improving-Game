"""
train.py
--------
Trains the Q-learning agent by playing many games of Snake, headlessly
(no rendering) for speed. Saves the learned Q-table to disk, prints
progress, and plots the score/epsilon curves so you can literally see
the agent getting better over time.

Usage:
    python train.py                 # trains for 300 games, headless (fast)
    python train.py --games 500     # customize number of training games
    python train.py --watch         # render every game while training (slow, for demo)
"""

import argparse
import pickle

import matplotlib.pyplot as plt

from agent import QLearningAgent
from snake_game import SnakeGameAI

Q_TABLE_PATH = "trained_q_table.pkl"


def train(num_games=300, render=False, speed=200):
    game = SnakeGameAI(render=render, speed=speed)
    agent = QLearningAgent()

    scores = []
    mean_scores = []
    epsilons = []
    total_score = 0
    record = 0

    while agent.n_games < num_games:
        state_old = agent.get_state(game)
        action = agent.get_action(state_old)
        reward, game_over, score = game.play_step(action)
        state_new = agent.get_state(game)

        agent.update(state_old, action, reward, state_new, game_over)

        if game_over:
            game.reset()
            agent.n_games += 1
            agent.decay_epsilon()

            if score > record:
                record = score

            scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            mean_scores.append(mean_score)
            epsilons.append(agent.epsilon)

            print(
                f"Game {agent.n_games:4d} | Score: {score:3d} | "
                f"Record: {record:3d} | Mean Score: {mean_score:5.2f} | "
                f"Epsilon: {agent.epsilon:.3f} | States learned: {len(agent.q_table)}"
            )

    # Save the trained Q-table so play.py can load it later
    with open(Q_TABLE_PATH, "wb") as f:
        pickle.dump(dict(agent.q_table), f)
    print(f"\nSaved trained Q-table to {Q_TABLE_PATH} ({len(agent.q_table)} states learned)")

    plot_training(scores, mean_scores, epsilons)


def plot_training(scores, mean_scores, epsilons):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7))

    ax1.plot(scores, label="Score per game", alpha=0.4, color="steelblue")
    ax1.plot(mean_scores, label="Running mean score", color="darkorange", linewidth=2)
    ax1.set_xlabel("Game #")
    ax1.set_ylabel("Score")
    ax1.set_title("Training Progress: Score Over Time")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epsilons, color="seagreen")
    ax2.set_xlabel("Game #")
    ax2.set_ylabel("Epsilon (exploration rate)")
    ax2.set_title("Exploration Rate Decay Over Time")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_progress.png", dpi=120)
    print("Saved training plot to training_progress.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=300, help="Number of games to train for")
    parser.add_argument("--watch", action="store_true", help="Render the game while training (slower)")
    parser.add_argument("--speed", type=int, default=200, help="Game speed (FPS) when rendering")
    args = parser.parse_args()

    train(num_games=args.games, render=args.watch, speed=args.speed)
