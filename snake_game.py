"""
snake_game.py
-------------
A minimal Snake game environment built with pygame, designed to be
controlled by an AI agent instead of a human player.

The game exposes a simple interface the agent needs:
    - reset()            -> starts a new game
    - play_step(action)  -> advances the game by one move, returns
                             (reward, game_over, score)

Rendering can be turned off (render=False) for fast headless training,
and turned on (render=True) to watch the agent play in real time.
"""

import random
from collections import namedtuple
from enum import Enum

import pygame

pygame.init()
FONT = pygame.font.SysFont("arial", 24)

Point = namedtuple("Point", "x, y")

# Colors
WHITE = (255, 255, 255)
RED = (220, 60, 60)
GREEN1 = (0, 180, 90)
GREEN2 = (0, 120, 60)
BLACK = (10, 10, 20)

BLOCK_SIZE = 20
DEFAULT_SPEED = 40  # frames per second when rendering


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


class SnakeGameAI:
    def __init__(self, width=480, height=360, render=True, speed=DEFAULT_SPEED):
        self.width = width
        self.height = height
        self.render_enabled = render
        self.speed = speed

        if self.render_enabled:
            self.display = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("Snake AI — Q-Learning Agent")
            self.clock = pygame.time.Clock()
        else:
            self.display = None
            self.clock = None

        self.reset()

    def reset(self):
        self.direction = Direction.RIGHT
        self.head = Point(self.width // 2, self.height // 2)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - (2 * BLOCK_SIZE), self.head.y),
        ]
        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0

    def _place_food(self):
        x = random.randint(0, (self.width - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.height - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.snake:
            self._place_food()

    def play_step(self, action):
        """
        action: one-hot list of length 3, relative to current direction
                [1,0,0] = keep going straight
                [0,1,0] = turn right
                [0,0,1] = turn left
        Returns: (reward, game_over, score)
        """
        self.frame_iteration += 1

        if self.render_enabled:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    quit()

        old_distance = self._distance_to_food(self.head)

        self._move(action)
        self.snake.insert(0, self.head)

        reward = 0
        game_over = False

        # Ending the episode if snake dies OR takes too long (prevents infinite loops
        # early in training when the agent hasn't learned anything useful yet)
        if self._is_collision() or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()
            # small reward shaping: encourage moving toward food, discourage
            # moving away from it — this speeds up learning significantly
            # compared to pure sparse rewards (+10 / -10 only)
            new_distance = self._distance_to_food(self.head)
            reward = 1 if new_distance < old_distance else -1

        if self.render_enabled:
            self._update_ui()
            self.clock.tick(self.speed)

        return reward, game_over, self.score

    def _distance_to_food(self, point):
        return abs(point.x - self.food.x) + abs(point.y - self.food.y)

    def _is_collision(self, point=None):
        if point is None:
            point = self.head
        # hits wall
        if (
            point.x > self.width - BLOCK_SIZE
            or point.x < 0
            or point.y > self.height - BLOCK_SIZE
            or point.y < 0
        ):
            return True
        # hits itself
        if point in self.snake[1:]:
            return True
        return False

    def is_collision_at(self, point):
        """Public helper used by the agent to check danger in a given direction."""
        return self._is_collision(point)

    def _move(self, action):
        # clockwise order used to compute relative turns
        clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clockwise.index(self.direction)

        if action == [1, 0, 0]:
            new_dir = clockwise[idx]  # straight, no change
        elif action == [0, 1, 0]:
            new_dir = clockwise[(idx + 1) % 4]  # right turn
        else:  # [0, 0, 1]
            new_dir = clockwise[(idx - 1) % 4]  # left turn

        self.direction = new_dir

        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)

    def _update_ui(self):
        self.display.fill(BLACK)

        for i, point in enumerate(self.snake):
            color = GREEN1 if i == 0 else GREEN2
            pygame.draw.rect(self.display, color, pygame.Rect(point.x, point.y, BLOCK_SIZE, BLOCK_SIZE))

        pygame.draw.rect(self.display, RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))

        score_surface = FONT.render(f"Score: {self.score}", True, WHITE)
        self.display.blit(score_surface, (5, 5))
        pygame.display.flip()
