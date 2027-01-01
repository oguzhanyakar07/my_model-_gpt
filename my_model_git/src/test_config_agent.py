from config_agent import START, search, neighbors


def test_policy():
    def score(p):
        return dict(val=2-(p["d"]-64)*.005-p["sigma"]-10*p["lr"], time=1, mem_MB=1, params=1)

    def run(**kw):
        return search(score, score(START)["val"], **kw)

    log = run()
    assert log == run()
    assert log[1]["future"] > 0
    assert log[1]["q_after"] != run(gamma=0)[1]["q_after"]
    assert log[0]["q_after"] != run(alpha=.1)[0]["q_after"]
    assert [r["agent"] for r in run(agents=2)] == [0, 1, 0, 1]
    for agents in (1, 2):
        records = run(agents=agents)
        assert len({tuple(sorted(r["candidate"].items())) for r in records}) == 4
        for k, r in enumerate(records):
            assert (r["action"], r["candidate"]) in list(neighbors(r["current"]))
            assert r["best_val"] == min(x["val"] for x in records[:k+1])
            if k+agents >= len(records):
                assert r["future"] == 0
    rejected = search(score, 0.)
    assert all(r["current"] == START and r["reward"] < 0 for r in rejected)


if __name__ == "__main__":
    test_policy()
    print("Q updates, rejection, budget and shared search OK")
