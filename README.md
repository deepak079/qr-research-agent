# Toward an autonomous alpha-research agent. Part 1: post-training an LLM for good research behavior

Project page: open `index.html`, or the GitHub Pages site for this repository.

A synthetic quantitative-research environment where every task has a hidden ground truth, used to compare a frontier
agent (Claude Sonnet), an open model (Qwen3.5-9B), scripted statistical baselines, and one round of rejection-sampling
fine-tuning.

## Contents

| Path | What it is |
|---|---|
| `index.html` | The project page |
| `figures/` | Figures on the page, drawn by `make_figures.py` |
| `data/summary.csv` | Headline metrics per run on the 96-task evaluation set |
| `data/per_task_eval_v2.csv` | Per-task scores for every run (Sonnet, Qwen3.5-9B before and after fine-tuning, scripted baselines) |
| `data/invalid_causes.csv` | Why answers were invalid, before and after fine-tuning |
| `data/rft_round1_train_log.jsonl` | Training loss and gradient norm per optimizer step |
| `data/rft_round1_acceptance.txt` | Rejection-sampling pass rates by trap and null/real group |

Redraw every figure from the data:

```bash
uv run --with matplotlib --with pandas python make_figures.py
```

The task generator, grader, training pipeline and evaluation tooling live in a private repository, available on request.
