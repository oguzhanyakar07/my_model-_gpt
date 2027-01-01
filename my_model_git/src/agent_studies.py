"""Part III: one-factor agent comparisons under a common four-trial budget."""
import json
from config_agent import START, search
from engine import ROOT, run_many, key

RES = ROOT / "results"
REFERENCE = dict(alpha=.5, gamma=.9, agents=1)
POLICIES = {"reference": REFERENCE, "32": dict(REFERENCE, alpha=.1),
            "33": dict(REFERENCE, gamma=0.), "34": dict(REFERENCE, agents=2)}


def experiment(corpus):
    def cfg(point):
        return dict(point, corpus=corpus, steps=2000, seed=451)

    baseline = run_many([cfg(START)])[0]["val"]
    records = {}
    for label, policy in POLICIES.items():
        def score(point):
            c = cfg(point)
            r = run_many([c], workers=1)[0]
            assert r["curve"][-1][0] == 2000
            return r

        log = search(score, baseline, **policy)
        records[label] = dict(policy=policy, trials=log, train_s=sum(t["train_s"] for t in log))
        print(corpus, label, [(t["action"], round(t["val"], 5)) for t in log], flush=True)
    unique = {key(cfg(t["candidate"])): t["train_s"] for r in records.values() for t in r["trials"]}
    result = dict(corpus=corpus, seed=451, steps=2000, baseline_val=baseline, policies=records,
                  unique_trials=len(unique), unique_train_s=sum(unique.values()))
    (RES / f"agent_{corpus}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    for corpus in ("en", "tr"):
        experiment(corpus)
