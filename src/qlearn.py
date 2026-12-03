"""Tabular Q-learning from scratch."""
import numpy as np


class QAgent:
    def __init__(self, n_actions=3, alpha=0.1, gamma=0.9, seed=0):
        self.q = {}
        self.n_actions = n_actions
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)

    def values(self, state):
        if state not in self.q:
            self.q[state] = np.zeros(self.n_actions)
        return self.q[state]

    def act(self, state, epsilon):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(self.values(state).argmax())

    def update(self, s, a, r, s2, done):
        target = r if done else r + self.gamma * self.values(s2).max()
        self.values(s)[a] += self.alpha * (target - self.values(s)[a])
