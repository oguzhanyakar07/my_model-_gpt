"""Ana proje: Part I + II hiperparametre incelemeleri (iki korpus, her seferinde tek ayar değişir)."""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from engine import BASE, run_many

ROOT = Path(__file__).parent
FIG, RES = ROOT / "figures", ROOT / "results"
TAGS = (("E", "en"), ("T", "tr"))
STEPS = 2000                                                      # inceleme bütçesi
SEEDS = (451, 1, 2, 3, 4)                                         # baseline'ın gürültü ölçümü

# no: (başlık, ayar adı, denenen değerler)
STUDIES = {
    2: ("embedding dimension d", "d", (32, 64, 96, 128)),
    3: ("context length T", "T", (32, 64, 128)),
    4: ("Transformer blocks L", "L", (1, 2, 3, 4)),
    5: ("attention heads h", "n_head", (1, 2, 4, 8)),
    6: ("batch size B", "B", (8, 16, 32, 64)),
    9: ("feedforward width d_ff", "d_ff", (64, 128, None, 512)),  # None = 4d = 256
    10: ("dropout p", "dropout", (0.0, 0.05, 0.1, 0.2)),
    15: ("weight decay λ", "wd", (0.0, 0.01, 0.1, 1.0)),
    16: ("gradient clipping c", "clip", (0.0, 0.25, 1.0, 4.0)),   # 0 = kapalı
    17: ("initial weight std σ_W", "sigma", (0.005, 0.02, 0.05, 0.1)),
    20: ("warmup steps N_w", "warmup", (0, 100, 200, 400)),
    30: ("weight tying", "tied", (False, True)),
}
LRS = {"const": (3e-4, 1e-3, 3e-3, 1e-2), "cosine": (1e-3, 3e-3, 1e-2)}
N_ITER = 8000                                                     # 7 no'lu inceleme: tek uzun koşunun eğrisi


def cfg_of(name, **kw):
    return {"corpus": name, "steps": STEPS, **kw}


def all_configs():
    out = []
    for _, name in TAGS:
        out += [cfg_of(name, seed=s) for s in SEEDS]
        out += [cfg_of(name, lr=lr, schedule=s) for s, lrs in LRS.items() for lr in lrs]
        out += [cfg_of(name, **{k: v}) for _, k, vals in STUDIES.values() for v in vals]
        out.append({"corpus": name, "steps": N_ITER, "eval_every": 500})
    return out


def noise(name):
    """Baseline'ın seed'ler arası val ortalaması ve std'si."""
    v = [r["val"] for r in run_many([cfg_of(name, seed=s) for s in SEEDS])]
    return st.mean(v), st.stdev(v)


def selected():
    """results/selected.json: {"E1": {...}, "E2": {...}, "T1": ..., "T2": ...} (sonradan dolar)"""
    p = RES / "selected.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def show(v):
    if v is None:
        return "256"
    return {False: "untied", True: "tied"}[v] if isinstance(v, bool) else f"{v:g}"


def mark(ax, xs, ys, key, tag, vals):
    """★: incelemede en iyi; seçimler belli olunca model adları yazılır."""
    ok = [i for i, y in enumerate(ys) if math.isfinite(y)]
    b = min(ok, key=lambda i: ys[i])
    ax.plot(xs[b], ys[b], "*", ms=16, color="C3", zorder=5, label="best validation")
    for name, c in selected().items():
        v = c.get(key, BASE[key])
        if name[0] == tag and v in vals:
            i = vals.index(v)
            ax.annotate(name, (xs[i], ys[i]), xytext=(0, 12 if name[1] == "1" else -20), textcoords="offset points",
                        ha="center", fontweight="bold")


def finish(fig, axes, no):
    axes[0].set_ylabel("validation loss (nats)")
    axes[0].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_s{no:02d}.png", dpi=150)
    plt.close(fig)


def report():
    rows, stats = [], {tag: noise(name) for tag, name in TAGS}
    for tag, (m, s) in stats.items():
        print(f"{tag}0 ({STEPS} adım, {len(SEEDS)} seed): val {m:.4f} ± {s:.4f}")

    for no, (title, key, vals) in sorted(STUDIES.items()):
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        xs = list(range(len(vals)))
        for j, (tag, name) in enumerate(TAGS):
            rs = run_many([cfg_of(name, **{key: v}) for v in vals])
            ys = [r["val"] for r in rs]
            m, s = stats[tag]
            axes[j].axhspan(m - 2 * s, m + 2 * s, color="gray", alpha=0.2, label="baseline mean ± 2 std (5 seeds)")
            axes[j].plot(xs, ys, "o-", color=f"C{j}")
            mark(axes[j], xs, ys, key, tag, vals)
            axes[j].set_title(f"No. {no}, {'English' if tag == 'E' else 'Turkish'}: {title}", fontsize=10)
            axes[2].bar([x + (j - 0.5) * 0.38 for x in xs], [r["time"] for r in rs], 0.38, color=f"C{j}", label=name.upper())
            for v, r in zip(vals, rs):
                rows.append({"no": no, "setting": title, "corpus": tag, "value": show(v), "val": r["val"], "train": r["train"],
                             "gap": r["gap"], "time_s": r["time"], "params": r["params"],
                             "delta_in_std": (r["val"] - m) / s})
        for ax in axes:
            ax.set_xticks(xs, [show(v) for v in vals])
        axes[2].set_title("training time (s, 4 parallel runs)", fontsize=10)
        axes[2].legend(fontsize=7)
        finish(fig, axes, no)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))             # 1: η ve programı
    for j, (tag, name) in enumerate(TAGS):
        pts = [(s, lr) for s, lrs in LRS.items() for lr in lrs]
        rs = dict(zip(pts, run_many([cfg_of(name, lr=lr, schedule=s) for s, lr in pts])))
        for s, lrs in LRS.items():
            axes[j].semilogx(lrs, [rs[(s, lr)]["val"] for lr in lrs], "o-", label=s)
        best = min(pts, key=lambda p: rs[p]["val"])
        axes[j].plot(best[1], rs[best]["val"], "*", ms=16, color="C3", label="best validation")
        for nm, c in selected().items():
            p = (c.get("schedule", "const"), c.get("lr", 1e-3))
            if nm[0] == tag and p in rs:
                axes[j].annotate(nm, (p[1], rs[p]["val"]), xytext=(0, 12), textcoords="offset points", fontweight="bold")
        axes[j].set_title(f"No. 1, {'English' if tag == 'E' else 'Turkish'}: learning rate η and schedule", fontsize=10)
        axes[j].set_xlabel("η")
        m, s = stats[tag]
        rows += [{"no": 1, "setting": "learning rate / schedule", "corpus": tag, "value": f"{lr:g} {sc}", "val": r["val"],
                  "train": r["train"], "gap": r["gap"], "time_s": r["time"], "params": r["params"],
                  "delta_in_std": (r["val"] - m) / s} for (sc, lr), r in rs.items()]
    finish(fig, axes, 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))             # 7: N_iter
    for j, (tag, name) in enumerate(TAGS):
        r = run_many([{"corpus": name, "steps": N_ITER, "eval_every": 500}])[0]
        axes[j].plot(*zip(*r["curve"][1:]), "o-", color=f"C{j}", label="validation loss")
        axes[j].set_title(f"No. 7, {'English' if tag == 'E' else 'Turkish'}: training updates N_iter", fontsize=10)
        axes[j].set_xlabel("update")
        m, s = stats[tag]
        rows += [{"no": 7, "setting": "training updates", "corpus": tag, "value": str(k), "val": v, "train": "", "gap": "",
                  "time_s": r["time"] * k / N_ITER, "params": r["params"], "delta_in_std": (v - m) / s}
                 for k, v in r["curve"] if k in (1000, 2000, 4000, 8000)]
    finish(fig, axes, 7)

    rows.sort(key=lambda r: (r["no"], r["corpus"]))
    RES.mkdir(exist_ok=True)
    with open(RES / "studies.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'no':>3} {'':2}{'değer':>13}{'val':>9}{'G':>8}{'süre':>7}{'param':>9}{'Δ/std':>8}")
    for r in rows:
        g = f"{r['gap']:+.3f}" if r["gap"] != "" else ""
        print(f"{r['no']:>3} {r['corpus']:2}{r['value']:>13}{r['val']:>9.4f}{g:>8}{r['time_s']:>7.0f}{r['params']:>9}{r['delta_in_std']:>+8.1f}")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    if "report" not in sys.argv:
        run_many(all_configs())
    report()
