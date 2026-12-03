"""Gradio app: watch the Q-learning agent play Snake."""
import os
import pickle
import tempfile

import numpy as np
import gradio as gr
from PIL import Image, ImageDraw

from src.snake import SnakeEnv

with open("results/qtable.pkl", "rb") as f:
    Q = pickle.load(f)
COLORS = {0: (255, 255, 255), 1: (46, 139, 87), 2: (255, 99, 71), 3: (0, 100, 0)}
CELL = 32


def frame(env):
    g = env.render()
    n = env.size
    im = Image.new("RGB", (n * CELL, n * CELL + 28), "white")
    d = ImageDraw.Draw(im)
    for r in range(n):
        for c in range(n):
            d.rectangle([c * CELL, r * CELL + 28, (c + 1) * CELL - 1, (r + 1) * CELL + 27], fill=COLORS[int(g[r, c])],
                        outline=(235, 235, 235))
    d.text((6, 8), f"score {env.score}", fill="black")
    return im


def play(seed, max_steps=500):
    env = SnakeEnv(size=10, seed=int(seed))
    s = env.reset(); frames = [frame(env)]; done = False
    while not done and len(frames) < max_steps:
        s, _, done = env.step(int(Q.get(s, np.zeros(3)).argmax()))
        frames.append(frame(env))
    path = os.path.join(tempfile.mkdtemp(), "game.gif")
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
    return path, f"Final score: {env.score} apples in {len(frames) - 1} moves."


def evaluate(n):
    scores = []
    for sd in range(int(n)):
        env = SnakeEnv(size=10, seed=1000 + sd); s = env.reset(); done = False; t = 0
        while not done and t < 4000:
            s, _, done = env.step(int(Q.get(s, np.zeros(3)).argmax())); t += 1
        scores.append(env.score)
    return f"{int(n)} greedy games: mean {np.mean(scores):.1f} apples, best {max(scores)}, worst {min(scores)}."


with gr.Blocks(title="Snake Q-learning") as demo:
    gr.Markdown("# Snake, played by a tabular Q-learning agent (from scratch)\nPick a seed (it decides where the food appears) and watch the trained agent play.")
    with gr.Row():
        seed = gr.Number(value=123, precision=0, label="Game seed")
        btn = gr.Button("Play a game", variant="primary")
    gif = gr.Image(label="Game replay", type="filepath"); res = gr.Markdown()
    btn.click(play, seed, [gif, res])
    with gr.Row():
        n = gr.Slider(10, 100, value=30, step=10, label="Games"); b2 = gr.Button("Evaluate the agent")
    ev = gr.Markdown(); b2.click(evaluate, n, ev)

if __name__ == "__main__":
    demo.launch()
