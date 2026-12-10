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
but only validation *accuracy*, as in Roboflow Labs' study. Much of its few-shot advantage is prior knowledge of what digits
look like, written into the weights.

## Layout
- `docs/`: the interactive article (plain HTML/CSS/JS, no build step), served by GitHub Pages. `docs/data/results.json` holds every weight, call and note.
- `experiments/`: `wsp_lib.py` (models, gradient descent, ridge, the agent loop) and `run_experiments.py`. Every LLM reply is cached in `experiments/cache/`, so `python run_experiments.py` reproduces the results without API calls.
- `notebook/`: the first, single-setting Jupyter notebook (`wsp_tiny.ipynb`, built by `build_notebook.py`).
- `video/`: a 3-minute narrated walkthrough of the article. `beats.json` (script) → `gai tts` per beat → `record.py` (drives the page in headless Chromium, captures DevTools screencast frames) → `assemble.py` (1080p30 MP4, music ducked under the voice, SRT captions).
- `experiments/analysis.py`: robustness to one-pixel shifts and pixel noise, weight sparsity, first-call vs final scores (`docs/data/analysis.json`).

## Reproduce
```bash
pip install -r requirements.txt
cd experiments && python run_experiments.py          # replays the cache; set OPENAI_API_KEY and change the model to run fresh
cd ../docs && python -m http.server 8000              # open http://localhost:8000
```

## Background
- Amparo et al., [Weight-Space Programming shows promise for recursive vision improvement](https://labs.roboflow.com/blog/weight-space-programming/), Roboflow Labs, Dec 2026.
- Takehi, Teoh, Zhang, Khattab, [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), MIT, Nov 2026.
- N. Barry, [Can a Linear Program Do Weight-Space Programming?](https://nathan.rs/posts/weight-space-lp/), Nov 2026.

Sustainability Lab, IIT Gandhinagar.
