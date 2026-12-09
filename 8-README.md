# Snake · تعلّم معزز من الصفر

<div dir="rtl">

**وكيل Q-learning جدولي بيتعلّم يلعب Snake، والبيئة والخوارزمية الاتنين مكتوبين بـ NumPy من غير مكتبات تعلّم معزز.**

![Snake · تعلّم معزز من الصفر](results/learning_curve.png)

- متوسط **17.5 تفاحة** في 50 لعبة تقييم جشعة، وأعلى نتيجة 36 وأقلها 5، بعد 5,000 دورة تدريب في ثانيتين.
- تعلّم 256 حالة من 2,048 حالة ممكنة، والحالات 11 خاصية ثنائية بس.
- منحنى التعلّم وملف GIF للعبة الحقيقية محفوظين في `results/`.

## جرّبه في 30 ثانية

```bash
git clone https://github.com/shenoudaemad/snake-qlearning
cd snake-qlearning
./run_app.sh
```

على ويندوز: `run_app.bat`. الأمر بيعمل بيئة بايثون، ويسطّب المطلوب، ويشغّل التطبيق، وتفتح الرابط اللي بيطبعه. من غير أي مفتاح ولا حساب.

## الحدود

الحالات مجرّدة (11 بت) فالموديل مش بيشوف اللوحة كاملة، وده اللي بيخليه يقف عند مستوى معيّن. مفيش شبكة عصبية ولا DQN.

الصور الباقية (results/learning_curve.png` و `results/trained_game.gif) والنتايج الكاملة في `results/`.

</div>

---

# Snake with Q-Learning (from scratch) (English)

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

## Run the app (ready to use)

Watch the trained Q-learning agent play Snake as an animated replay, pick any seed, and evaluate it over many games.

```bash
git clone https://github.com/shenoudaemad/snake-qlearning
cd snake-qlearning
./run_app.sh          # Windows: double-click run_app.bat
```

That creates a virtualenv, installs the requirements and starts the app. Open the printed
address (usually http://127.0.0.1:7860) in your browser. Or do it by hand:

```bash
pip install -r requirements.txt
python app.py
```

Needs Python 3.9+. The app is a [Gradio](https://gradio.app) UI in [`app.py`](app.py).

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
