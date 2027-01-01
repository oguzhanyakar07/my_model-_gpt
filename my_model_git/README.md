# Character-level GPT in PyTorch

How much can a short search improve a small language model? I compared a baseline Transformer with two alternatives on Tiny Shakespeare and Nutuk. I chose one configuration manually and used a tabular Q-learning agent to choose the other. The model implements causal attention, layer normalization, GELU, sampling and Adam explicitly using PyTorch tensors and autograd.

![Test loss, perplexity and generation time](figures/test_metrics.png)

## Try it without a dataset

Use Python 3.13 and run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/demo.py
python src/test_config_agent.py
```

The demo trains a tiny two-head model on a repeating pattern for 60 updates. The agent test checks the Q update, search budget and handling of rejected candidates. Neither requires pretrained weights.

## Results

These are recorded results from the full experiments at seed 451. Test cross-entropy is in nats per character. Improvement is the percentage reduction from the baseline on the same text.

| Text | Model | Parameters | Test CE | Improvement |
|---|---|---:|---:|---:|
| Tiny Shakespeare | E0 · Baseline | 112,000 | 1.7200 | — |
| Tiny Shakespeare | E1 · Manual | 241,728 | 1.7053 | 0.85% |
| Tiny Shakespeare | E2 · Agent | 325,024 | 1.6642 | 3.25% |
| Nutuk | T0 · Baseline | 115,968 | 1.3603 | — |
| Nutuk | T1 · Manual | 247,680 | 1.3144 | 3.38% |
| Nutuk | T2 · Agent | 331,968 | 1.3160 | 3.25% |

The manual models had the lowest mean validation loss over seeds 451, 42 and 2026. The agent achieved the lowest English test loss at the reporting seed. An earlier coursework validation split included the English test segment, which limits its independence. The final search used the new validation split only. These two texts differ in genre, vocabulary and length, so their losses cannot establish relative language difficulty.

![Training curves across seeds](figures/training_curves.png)

## Train on your own local copies

The original texts are excluded. Supply authorized UTF-8, NFC copies in a directory named `data/` at the repository root.

- `data/tiny_shakespeare.txt` — Tiny Shakespeare (William Shakespeare).
- `data/NutukE451.txt` — Nutuk (Mustafa Kemal Atatürk, prepared by Mehmet Murat Sezer, Yakamoz). The loader starts at “Samsun’a Çıktığım Gün”.

The loader preserves case, splits each text in order (90% training, 5% validation, 5% test) and builds the vocabulary from training text alone. Other editions may have different characters and splits.

```bash
cd src
python train.py E1 --steps 100
python train.py T2 --steps 100
```

Choose any model ID from the table. Omit `--steps` for the full budget of 24,500 English or 28,750 Turkish updates. Use `--seed 42` to change the random seed. The training command saves weights and loss history in `src/runs/` and reports validation loss. Repeating the same model, seed and budget replaces that local run.

## Experiments

Run these commands from `src/`. The full experiments are CPU-intensive.

| Command | Purpose |
|---|---|
| `python fp_benchmarks.py 6.1 6.2` | Check floating-point spacing and cancellation without corpora |
| `python config_agent.py` | Run a short four-trial search on each corpus |
| `python agent_studies.py` | Compare four search policies with 2,000 updates per candidate |
| `python studies.py` | Run the hyperparameter sweeps |
| `python run_baselines.py` | Create the original E0 and T0 checkpoints needed below |
| `python fp_benchmarks.py 6.3 6.4 6.5 6.5a 6.5b` | Compare matrix products, softmax and precision policies after training baselines |
| `python a7_analysis.py 7.1 7.2 7.3a` | Study embeddings, attention, cost and gradients after the precision experiments |

The search uses a positive reward when validation loss falls. Each policy gets four trials. The agent can change one parameter by one grid step per trial. The short budget limits what it can explore.

![Agent search across both texts](figures/agent_search.png)

The top-level [results](results/) directory contains selected historical measurements. New experiments write under `src/`. This public subset excludes the full submission, datasets, checkpoints and private documents. The study numbers in CSV files refer to the original experiments. Memory estimates in the precision study exclude activations. Pure FP16 produced nonfinite values during training.

## Development

I developed the original GPT and chose the manual model settings. I used Claude and OpenAI Codex for mathematical discussion, implementation, debugging, experiments and documentation. The configuration search uses the local Q-learning code in [config_agent.py](src/config_agent.py).

