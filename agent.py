"""
agent.py
--------
A tabular Q-Learning agent, built from scratch (no ML libraries), that
learns to play Snake purely through trial, error, and reward.

Core idea (the Bellman equation):

    Q(state, action) <- Q(state, action) + alpha * [reward + gamma * max(Q(next_state, :)) - Q(state, action)]

Where:
    alpha (learning rate)   -> how much new information overrides old
    gamma (discount factor) -> how much the agent values future rewards vs immediate ones
    epsilon                 -> probability of exploring (random move) vs
                               exploiting (best known move) -- decays over time
                               so the agent explores a lot early on and relies
                               on learned knowledge later
"""

import random
from collections import defaultdict

import numpy as np

from snake_game import Direction, Point, BLOCK_SIZE


class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.99):
        self.n_games = 0
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: maps state (tuple of 11 booleans) -> array of 3 action-values
        # defaultdict means any never-before-seen state starts at all zeros
        self.q_table = defaultdict(lambda: np.zeros(3))

    def get_state(self, game):
        head = game.snake[0]
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight ahead
            (dir_r and game.is_collision_at(point_r))
            or (dir_l and game.is_collision_at(point_l))
            or (dir_u and game.is_collision_at(point_u))
            or (dir_d and game.is_collision_at(point_d)),

            # Danger to the right (relative)
            (dir_u and game.is_collision_at(point_r))
            or (dir_d and game.is_collision_at(point_l))
            or (dir_l and game.is_collision_at(point_u))
            or (dir_r and game.is_collision_at(point_d)),

            # Danger to the left (relative)
            (dir_d and game.is_collision_at(point_r))
            or (dir_u and game.is_collision_at(point_l))
            or (dir_r and game.is_collision_at(point_u))
            or (dir_l and game.is_collision_at(point_d)),

            # Current direction
            dir_l, dir_r, dir_u, dir_d,

            # Food location relative to head
            game.food.x < game.head.x,  # food is left
            game.food.x > game.head.x,  # food is right
            game.food.y < game.head.y,  # food is up
            game.food.y > game.head.y,  # food is down
        ]

        return tuple(int(x) for x in state)

    def get_action(self, state):
        """Epsilon-greedy policy: explore randomly, or exploit best known action."""
        if random.random() < self.epsilon:
            move = random.randint(0, 2)
        else:
            move = int(np.argmax(self.q_table[state]))

        action = [0, 0, 0]
        action[move] = 1
        return action

    def update(self, state, action, reward, next_state, game_over):
        """The core Q-learning update rule (Bellman equation)."""
        action_index = action.index(1)

        current_q = self.q_table[state][action_index]

        if game_over:
            target_q = reward
        else:
            target_q = reward + self.gamma * np.max(self.q_table[next_state])

        # move current_q toward target_q by a fraction alpha
        self.q_table[state][action_index] = current_q + self.alpha * (target_q - current_q)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
