"""Snake environment written from scratch (grid world, 11-feature state)."""
import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = {UP: (-1, 0), RIGHT: (0, 1), DOWN: (1, 0), LEFT: (0, -1)}


class SnakeEnv:
    def __init__(self, size=10, seed=0):
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        c = self.size // 2
        self.snake = [(c, c), (c, c - 1), (c, c - 2)]  # head first
        self.direction = RIGHT
        self._place_food()
        self.steps_since_food = 0
        self.score = 0
        return self._state()

    def _place_food(self):
        free = [(r, c) for r in range(self.size) for c in range(self.size) if (r, c) not in self.snake]
        self.food = free[self.rng.integers(len(free))]

    def _danger(self, direction):
        dr, dc = MOVES[direction]
        r, c = self.snake[0][0] + dr, self.snake[0][1] + dc
        return int(not (0 <= r < self.size and 0 <= c < self.size) or (r, c) in self.snake)

    def _state(self):
        """11 binary features: danger straight/right/left, current direction (4),
        food up/down/left/right."""
        left = (self.direction - 1) % 4
        right = (self.direction + 1) % 4
        hr, hc = self.snake[0]
        fr, fc = self.food
        s = [
            self._danger(self.direction), self._danger(right), self._danger(left),
            int(self.direction == UP), int(self.direction == RIGHT),
            int(self.direction == DOWN), int(self.direction == LEFT),
            int(fr < hr), int(fr > hr), int(fc < hc), int(fc > hc),
        ]
        return tuple(s)

    def step(self, action):
        """action: 0 straight, 1 right turn, 2 left turn. Returns (state, reward, done)."""
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4
        dr, dc = MOVES[self.direction]
        head = (self.snake[0][0] + dr, self.snake[0][1] + dc)
        self.steps_since_food += 1
        done = (not (0 <= head[0] < self.size and 0 <= head[1] < self.size)
                or head in self.snake
                or self.steps_since_food > 40 * len(self.snake))
        if done:
            return self._state(), -10.0, True
        self.snake.insert(0, head)
        reward = -0.01
        if head == self.food:
            self.score += 1
            reward = 10.0
            self.steps_since_food = 0
            if len(self.snake) < self.size * self.size:
                self._place_food()
        else:
            self.snake.pop()
        return self._state(), reward, False

    def render(self):
        grid = np.zeros((self.size, self.size), dtype=np.uint8)
        grid[self.food] = 2
        for i, (r, c) in enumerate(self.snake):
            grid[r, c] = 3 if i == 0 else 1
        return grid
