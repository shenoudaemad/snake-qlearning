"""Replay one greedy game with the trained Q-table and save an animated GIF."""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

from src.snake import SnakeEnv

with open("results/qtable.pkl", "rb") as f:
    q = pickle.load(f)

env = SnakeEnv(size=10, seed=123)
s = env.reset()
cmap = ListedColormap(["white", "seagreen", "tomato", "darkgreen"])
frames = []
done = False
while not done and len(frames) < 600:
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    ax.imshow(env.render(), cmap=cmap, vmin=0, vmax=3)
    ax.set_title(f"score {env.score}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.canvas.draw()
    frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]))
    plt.close(fig)
    a = int(q.get(s, np.zeros(3)).argmax())
    s, r, done = env.step(a)
frames[0].save("results/trained_game.gif", save_all=True, append_images=frames[1:],
               duration=120, loop=0)
print(f"saved results/trained_game.gif ({len(frames)} frames, final score {env.score})")
