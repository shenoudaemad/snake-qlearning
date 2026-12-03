# Snake with Q-Learning (from scratch)

A tabular Q-learning agent that learns to play Snake from scratch — both the
environment and the learning algorithm are hand-written in NumPy, no gym, no RL
libraries.

## Results

| Metric | Value |
|---|---|
| Training | 5,000 episodes (~2 s on CPU), epsilon-greedy decay 1.0 -> 0.01 |
| Learned states | 256 of 2,048 possible |
| Greedy eval (50 games) | **mean 17.5 apples, max 36, min 5** |
| Last-100 training average | 14.6 apples |

![learning curve](results/learning_curve.png)
![trained game](results/trained_game.gif)

## How it works

- **State** (11 binary features): danger straight / left / right, current
  heading (4 bits), food direction relative to the head (4 bits).
- **Actions**: go straight, turn left, turn right.
- **Rewards**: +10 food, -10 collision, -0.01 per step, starvation cutoff.
- **Update**: Q(s,a) += alpha * (r + gamma * max Q(s') - Q(s,a)), alpha=0.1,
  gamma=0.9.

## Usage

```bash
pip install -r requirements.txt
python train.py   # trains, saves learning curve + Q-table to results/
python play.py    # replays a greedy game, saves results/trained_game.gif
```

## Layout

- `src/snake.py` — the Snake environment (grid, movement, food, rendering)
- `src/qlearn.py` — the tabular Q-learning agent
- `train.py`, `play.py` — training and GIF replay

## License

MIT — see [LICENSE](LICENSE).
