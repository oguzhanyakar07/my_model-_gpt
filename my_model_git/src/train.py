"""Train one of the six study configurations with an optional short budget."""
import argparse
import torch
from engine import run

SETTINGS = [
    dict(d=64, n_head=1, sigma=.02, lr=.001, schedule="const"),
    dict(d=96, n_head=4, sigma=.05, lr=.003, schedule="cosine"),
    dict(d=112, n_head=2, sigma=.02, lr=.001, schedule="const"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[c+str(i) for c in "ET" for i in range(3)])
    parser.add_argument("--steps", type=int, help="Default: original 50-epoch budget")
    parser.add_argument("--seed", type=int, default=451)
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    corpus, budget = ("en", 24500) if args.model[0] == "E" else ("tr", 28750)
    cfg = dict(SETTINGS[int(args.model[1])], corpus=corpus,
               steps=args.steps or budget, seed=args.seed)
    name = f"{args.model}_{args.seed}_{cfg['steps']}"
    result = run(cfg, save=name)
    print(f"{name}: validation CE {result['val']:.5f}, parameters {result['params']}")


if __name__ == "__main__":
    main()
