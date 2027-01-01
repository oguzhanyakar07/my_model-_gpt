"""Validation-only GPT search. L11 pp. 31–32: tabular Q update.
The search space, state aggregation and turn-taking policy are project choices.
"""
import json
import math
import random

GRID = dict(d=(64, 80, 96, 112, 128), sigma=(.02, .035, .05),
            lr=(.001, .002, .003), n_head=(1, 2, 4), schedule=("const", "cosine"))
START = {k: v[0] for k, v in GRID.items()}


def neighbors(point):
    for key, values in GRID.items():
        i = values.index(point[key])
        for delta in (1, -1):
            if 0 <= i + delta < len(values):
                yield key + ("+" if delta > 0 else "-"), dict(point, **{key: values[i+delta]})


def search(score, baseline, *, alpha=.5, gamma=.9, agents=1, seed=451, trials=4):
    """Agents have private incumbents and share a Q table and visited set.
    Full observation = incumbent + CE + last outcome. Aggregate Q by outcome
    to transfer action values across widths; this is an approximate state.
    """
    if not (0 < alpha <= 1 and 0 <= gamma < 1 and 1 <= agents <= trials and math.isfinite(baseline)):
        raise ValueError("invalid search parameters")
    rng = random.Random(seed)
    slots = [(START, baseline, "gain")] * agents
    seen = [START]
    q, log = {}, []
    best = math.inf
    for k in range(trials):
        who = k % agents
        point, loss, state = slots[who]
        options = [(a, p) for a, p in neighbors(point) if p not in seen]
        if not options:
            raise RuntimeError("no unvisited neighbor")
        values = [q.get((state, a), 0.) for a, _ in options]
        # Softmax exploration, temperature in nats/token.
        weights = [math.exp((v - max(values)) / .03) for v in values]
        i = rng.choices(range(len(options)), weights=weights)[0]
        action, candidate = options[i]
        result = score(candidate)
        val = result["val"]
        if not math.isfinite(val):
            raise ValueError("nonfinite validation loss")
        seen.append(candidate)
        reward = loss - val
        nxt = "gain" if reward > 0 else "miss"
        incumbent = candidate if reward > 0 else point
        slots[who] = incumbent, min(loss, val), nxt
        terminal = k + agents >= trials
        future = 0. if terminal else max((q.get((nxt, a), 0.) for a, p in neighbors(incumbent)
                                          if p not in seen), default=0.)
        old = values[i]
        q[state, action] = old + alpha * (reward + gamma * future - old)
        best = min(best, val)
        log.append(dict(trial=k+1, agent=who, state=state, current=point, current_val=loss,
                        action=action, probability=weights[i]/sum(weights), candidate=candidate,
                        val=val, reward=reward, future=future, q_before=old, q_after=q[state, action],
                        best_val=best, train_s=result["time"], state_MiB=result["mem_MB"],
                        params=result["params"]))
    return log


def pilot(corpus):
    import torch
    from engine import ROOT, run
    torch.set_num_threads(1)
    def score(point):
        return run(dict(point, corpus=corpus, steps=40, seed=451, eval_every=40))
    baseline = score(START)
    log = search(score, baseline["val"])
    path = ROOT / "runs" / f"pilot_{corpus}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(steps=40, baseline=baseline["val"], trials=log), indent=2))
    print(corpus, [(r["action"],round(r["reward"],5)) for r in log])


if __name__ == "__main__":
    for name in ("en", "tr"):
        pilot(name)
