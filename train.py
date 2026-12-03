"""Train the Q-learning agent on Snake; write learning curve + evaluation."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.qlearn import QAgent
from src.snake import SnakeEnv

EPISODES = int(os.environ.get("EPISODES", 5000))
os.makedirs("results", exist_ok=True)

env = SnakeEnv(size=10, seed=1)
agent = QAgent(seed=1)
scores = []
for ep in range(EPISODES):
    eps = max(0.01, 1.0 - ep / (EPISODES * 0.8))
    s = env.reset()
    done = False
    while not done:
        a = agent.act(s, eps)
        s2, r, done = env.step(a)
        agent.update(s, a, r, s2, done)
        s = s2
    scores.append(env.score)
    if (ep + 1) % 500 == 0:
        print(f"episode {ep + 1}/{EPISODES} avg100={np.mean(scores[-100:]):.2f}", flush=True)

# greedy evaluation
eval_scores = []
for g in range(50):
    s = env.reset()
    done = False
    while not done:
        a = int(agent.values(s).argmax())
        s, r, done = env.step(a)
    eval_scores.append(env.score)

window = 100
ma = np.convolve(scores, np.ones(window) / window, mode="valid")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(scores, alpha=0.15, color="steelblue", label="score")
ax.plot(range(window - 1, EPISODES), ma, color="navy", label=f"{window}-episode average")
ax.set_xlabel("episode"); ax.set_ylabel("apples eaten"); ax.legend(); ax.grid(True)
ax.set_title("Q-learning on Snake")
fig.tight_layout(); fig.savefig("results/learning_curve.png", dpi=110)

import pickle
with open("results/qtable.pkl", "wb") as f:
    pickle.dump(agent.q, f)
with open("results/metrics.json", "w") as f:
    json.dump({"episodes": EPISODES, "states_learned": len(agent.q),
               "avg_score_last_100_train": round(float(np.mean(scores[-100:])), 2),
               "eval_greedy_50_games": {"mean": round(float(np.mean(eval_scores)), 2),
                                        "max": int(max(eval_scores)),
                                        "min": int(min(eval_scores))}}, f, indent=2)
print(f"eval over 50 greedy games: mean={np.mean(eval_scores):.2f} max={max(eval_scores)}")
