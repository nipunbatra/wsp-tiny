# Programming weights by reading them

**Interactive article: https://nipunbatra.github.io/wsp-tiny/**

A tiny, fully inspectable version of *weight-space programming* (WSP): a language model (`gpt-6.2-astra`) improves a neural
network by reading its weights and writing new ones, with no gradients and no training loop. We race it against gradient
descent and a closed-form ridge fit on 8×8 handwritten digits (classes 3, 5, 8), in six settings:

| setting | gradient descent | ridge | language model |
|---|---|---|---|
| from scratch (linear, 195 weights), 10 shots | 0.953 | 0.949 | 0.953 |
| from scratch, 3 shots | 0.771 | 0.766 | **0.944** |
| from scratch, 10 shots, 20% wrong labels | 0.855 | 0.869 | **0.930** |
| pretrained (64→16→3 MLP, hidden layer trained on other digits), 10 shots | 0.930 | 0.911 | 0.935 |
| pretrained, 3 shots | 0.743 | 0.696 | **0.930** |
| pretrained, 10 shots, 20% wrong labels | 0.869 | 0.860 | **0.930** |

Held-out test accuracy (214 images), one agent run per setting, 12 forward calls each. The agent sees training predictions
but only validation *accuracy*, as in Roboflow Labs' study.

The same contest on two more datasets, shrunk to 8×8, four classes each (linear model from zeros, 288 test images):

| setting | gradient descent | ridge | language model |
|---|---|---|---|
| handwritten lowercase a, b, c, d (EMNIST), 10 shots | 0.847 | 0.854 | 0.851 |
| a, b, c, d, 3 shots | 0.757 | 0.771 | 0.757 |
| clothes: T-shirt, trousers, trainer, ankle boot (Fashion-MNIST), 10 shots | 0.910 | 0.913 | 0.917 |
| clothes, 3 shots | 0.872 | 0.899 | 0.903 |

`run_seeds.py` repeats the 3-shot runs on three random draws of training images, and adds EMNIST digits 3, 5, 8 prepared like the
letters (`docs/data/seeds.json`). Language model minus gradient descent, test accuracy points, per draw:

| 3 shots | draw 1 | draw 2 | draw 3 | first reply beats GD |
|---|---|---|---|---|
| digits 3, 5, 8 (scikit-learn) | +17.3 | +3.7 | +2.3 | 3 of 3 |
| digits 3, 5, 8 (EMNIST) | +15.7 | +17.6 | +13.0 | 3 of 3 |
| letters a, b, c, d | 0.0 | −0.3 | +8.7 | 0 of 3 |
| clothes | +3.1 | +4.9 | −1.4 | 0 of 3 |

The head start comes from prior knowledge of digits; it does not carry over to letters or clothes at 8×8.

### Other kinds of network (`experiments/run_zoo.py`, `docs/data/models.json`)

Three examples per class, three draws, mean test accuracy on normal / one-pixel-shifted images:

| network | digits 3, 5, 8 | letters a, b, c, d |
|---|---|---|
| weight grid: gradient descent / language model | 0.87 / 0.53, 0.95 / 0.58 | 0.75 / 0.55, 0.78 / 0.59 |
| kernel machine: SVM, SVM on shifted copies | 0.86 / 0.55, 0.88 / 0.81 | 0.74 / 0.54, 0.78 / 0.72 |
| kernel machine: language model draws prototypes | 0.96 / 0.59 | 0.79 / 0.60 |
| ... and designs the kernel (pixel mask, allowed shifts, widths) | 0.95 / 0.83 | **0.85 / 0.79** |
| concept network: tiny CNN, CNN on shifted copies | 0.87 / 0.62, 0.82 / 0.73 | 0.71 / 0.63, 0.72 / 0.68 |
| concept network: language model picks and builds concepts | 0.75 / 0.72 | 0.73 / 0.68 |
| ... with a separate planner that revises halfway (`zoo_v3.py`) | 0.87 / **0.81** | 0.75 / 0.70 |

## Layout
- `docs/`: the interactive article (plain HTML/CSS/JS, no build step), served by GitHub Pages. `docs/data/results.json` holds every weight, call and note.
- `experiments/`: `wsp_lib.py` (models, gradient descent, ridge, the agent loop) and `run_experiments.py`. Every LLM reply is cached in `experiments/cache/`, so `python run_experiments.py` reproduces the results without API calls.
- `notebook/`: the first, single-setting Jupyter notebook (`wsp_tiny.ipynb`, built by `build_notebook.py`).
- `video/`: a 3-minute narrated walkthrough of the article. `beats.json` (script) → `gai tts` per beat → `record.py` (drives the page in headless Chromium, captures DevTools screencast frames) → `assemble.py` (1080p30 MP4, music ducked under the voice, SRT captions).
- `experiments/datasets.py`: builds the 8×8 letter and clothing sets (saved in `experiments/data/`); `run_more.py` runs them.
- `experiments/analysis.py`: robustness to one-pixel shifts and pixel noise, weight sparsity, first-call vs final scores (`docs/data/analysis.json`).

## Reproduce
```bash
pip install -r requirements.txt
cd experiments && python run_experiments.py          # replays the cache; set OPENAI_API_KEY and change the model to run fresh
python run_more.py && python run_seeds.py --merge     # letters, clothes and the extra draws, also cached
cd ../docs && python -m http.server 8000              # open http://localhost:8000
```

## Background
- Amparo et al., [Weight-Space Programming shows promise for recursive vision improvement](https://labs.roboflow.com/blog/weight-space-programming/), Roboflow Labs, Dec 2026.
- Takehi, Teoh, Zhang, Khattab, [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), MIT, Nov 2026.
- N. Barry, [Can a Linear Program Do Weight-Space Programming?](https://nathan.rs/posts/weight-space-lp/), Nov 2026.

Sustainability Lab, IIT Gandhinagar.
