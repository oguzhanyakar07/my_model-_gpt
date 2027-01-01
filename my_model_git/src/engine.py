"""Deney motoru: orijinal GPT'nin ayarlanabilir uzantısı, optimizer'lar, önbellekli ve paralel koşular.
model.py / optim.py / trainer.py'a dokunulmaz; varsayılan ayarlar orijinal modelle bit bit aynıdır."""
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch
from corpus import get_batch, prepare
from model import GPT, SIGMA, cross_entropy, gelu, normal_param
from optim import Adam
from trainer import evaluate

ROOT = Path(__file__).parent
CACHE = ROOT / "results" / "runs.json"


# ---------- Model uzantısı ----------
class GPTX(GPT):
    """Orijinal GPT + d_ff, dropout p, weight tying, başlatma std'si sigma."""

    def __init__(self, V, T=64, d=64, L=2, n_head=1, d_ff=None, dropout=0.0, tied=False, sigma=SIGMA):
        super().__init__(V, T, d, L, n_head)
        self.p, self.tied = dropout, tied
        if d_ff and d_ff != 4 * d:
            for b in self.blocks:
                b.ffn.W1, b.ffn.b1 = normal_param(d, d_ff), torch.nn.Parameter(torch.zeros(d_ff))
                b.ffn.W2 = normal_param(d_ff, d)
        if tied:
            del self.W_voc                                        # logit = H·W_Eᵀ, tek matris
        if sigma != SIGMA:
            with torch.no_grad():
                for q in self.parameters():
                    if q.dim() == 2:
                        q.mul_(sigma / SIGMA)

    def drop(self, x):
        if not self.training or self.p == 0:
            return x
        return x * (torch.rand_like(x) >= self.p) / (1 - self.p)  # beklenen değer korunur

    def forward(self, X, Y=None):
        H = self.drop(self.embed(X))
        for b in self.blocks:
            H = H + self.drop(b.attn(b.ln1(H)))
            H = H + self.drop(b.ffn(b.ln2(H)))
        logits = self.ln_f(H) @ (self.W_E.T if self.tied else self.W_voc)
        return logits, None if Y is None else cross_entropy(logits, Y)


# ---------- Optimizer'lar ----------
class SGD:
    """v = μv + g,  θ = θ - ηv   (μ = 0: düz (S)GD)"""

    def __init__(self, params, lr, momentum=0.0):
        self.params, self.lr, self.mu = list(params), lr, momentum
        self.v = [torch.zeros_like(p) for p in self.params] if momentum else None

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for i, p in enumerate(self.params):
            g = p.grad
            if self.v is not None:
                g = self.v[i].mul_(self.mu).add_(g)
            p.sub_(self.lr * g)


def lr_at(k, cfg):
    """Isınma + sabit ya da cosine (η -> 0.1η).  k = 1, ..., steps"""
    if k <= cfg["warmup"]:
        return cfg["lr"] * k / cfg["warmup"]
    if cfg["schedule"] == "const":
        return cfg["lr"]
    t = (k - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


# ---------- Tek koşu ----------
BASE = dict(corpus="en", steps=1500, B=32, T=64, d=64, L=2, n_head=1, d_ff=None, dropout=0.0, tied=False,
            sigma=SIGMA, opt="adam", lr=1e-3, schedule="const", warmup=0, wd=0.0, clip=0.0,
            seed=451, batch_seed=None, eval_every=250)
_DATA = {}


def data(name):
    if name not in _DATA:
        _DATA[name] = prepare(name)
    return _DATA[name]


def build(cfg):
    keys = ("T", "d", "L", "n_head", "d_ff", "dropout", "tied", "sigma")
    return GPTX(data(cfg["corpus"])["V"], **{k: cfg[k] for k in keys})


def run(cfg, save=None, *, gap_every=None):
    """cfg: BASE'den farklı ayarlar -> ölçümler. Test kümesine ASLA bakmaz."""
    over, cfg = cfg, {**BASE, **cfg}
    torch.use_deterministic_algorithms(True)
    c = data(cfg["corpus"])
    B, T = cfg["B"], cfg["T"]
    torch.manual_seed(cfg["seed"])                                # başlatma, sonra dropout (aynı akış)
    model = build(cfg)
    params = list(model.parameters())
    opt = {"adam": lambda: Adam(params, lr=cfg["lr"]), "momentum": lambda: SGD(params, cfg["lr"], 0.9),
           "sgd": lambda: SGD(params, cfg["lr"]), "gd": lambda: SGD(params, cfg["lr"])}[cfg["opt"]]()
    bs = cfg["seed"] if cfg["batch_seed"] is None else cfg["batch_seed"]
    gen = torch.Generator().manual_seed(bs)                       # batch akışı ayrı
    curve, gnorms, t_train = [], [], 0.0
    # Kayıtlı final koşularında tüm train pencerelerini seyrek değerlendir.
    if gap_every is None:
        gap_every = 2500 if save else 0
    if gap_every < 0:
        raise ValueError("gap_every negatif olamaz")
    history = []

    def measure(step, final=False):
        val = evaluate(model, c["val"], T)
        curve.append((step, val))
        if final or step == cfg["steps"] or (gap_every and step % gap_every == 0):
            train = evaluate(model, c["train"], T)
            history.append((step, train, val, val - train))
            if save:
                print(f"[{save}] {step}/{cfg['steps']} train={train:.5f} val={val:.5f} G={val-train:+.5f}", flush=True)

    measure(0)
    for k in range(1, cfg["steps"] + 1):
        t0 = time.perf_counter()
        opt.zero_grad()
        if cfg["opt"] == "gd":                                    # tam gradyan: bütün train pencereleri
            idx = torch.arange(0, len(c["train"]) - T, T)[:, None] + torch.arange(T)
            for j in idx.split(B):
                loss = model(c["train"][j], c["train"][j + 1])[1]
                (loss * len(j) / len(idx)).backward()
        else:
            X, Y = get_batch(c["train"], B, T, gen)
            model(X, Y)[1].backward()
        gn = math.sqrt(sum((p.grad.double() ** 2).sum().item() for p in params))
        if cfg["clip"] and gn > cfg["clip"]:                      # yön aynı, uzunluk c
            for p in params:
                p.grad.mul_(cfg["clip"] / gn)
        opt.lr = lr_at(k, cfg)
        if cfg["wd"]:                                             # ayrık (AdamW): yalnız matrisler
            with torch.no_grad():
                for p in params:
                    if p.dim() == 2:
                        p.mul_(1 - opt.lr * cfg["wd"])
        opt.step()
        t_train += time.perf_counter() - t0
        gnorms.append(gn)
        if not math.isfinite(gn):
            if save:
                raise FloatingPointError(f"Geçersiz gradyan, adım {k}")
            measure(k, final=True)
            break
        if k % cfg["eval_every"] == 0 or k == cfg["steps"] or (gap_every and k % gap_every == 0):
            measure(k)
    _, train_loss, val, gap = history[-1]
    n = sum(p.numel() for p in params)
    n_state = {"adam": 2, "momentum": 1}.get(cfg["opt"], 0)
    if save:
        out = ROOT / "runs" / save
        out.mkdir(parents=True, exist_ok=True)
        with (out / "history.csv").open("w", newline="") as f:
            csv.writer(f).writerows([("step", "train_loss", "val_loss", "gap"), *history])
        torch.save({"cfg": cfg, "V": c["V"], "chars": c["chars"], "model": model.state_dict()}, out / "final.pt")
    return {"cfg": over, "val": val, "train": train_loss, "gap": gap, "history": history, "best_val": min(v for _, v in curve),
            "curve": curve, "grad_step": len(gnorms), "gnorm": gnorms[:-1:max(1, len(gnorms) // 100)] + gnorms[-1:], "time": t_train, "params": n,
            "mem_MB": n * 4 * (2 + n_state) / 2 ** 20}


# ---------- Önbellek ve paralel koşu ----------
def key(cfg):
    return json.dumps({k: v for k, v in sorted(cfg.items()) if v != BASE[k]})


def _load():
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def _init():
    torch.set_num_threads(1)


def _job(cfg):
    return key(cfg), run(cfg)


def run_many(cfgs, workers=4, log=print):
    """Her ayarı bir kez koşar; sonuçlar results/runs.json'da saklanır. -> cfgs sırasıyla sonuçlar"""
    cache = _load()
    todo = {key(c): c for c in cfgs if key(c) not in cache}
    if todo:
        log(f"{len(todo)} yeni koşu ({len(cfgs)} istendi), {workers} işçi")
        CACHE.parent.mkdir(exist_ok=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(workers, initializer=_init) as ex:
            for i, (k, r) in enumerate(ex.map(_job, todo.values()), 1):
                cache[k] = r
                CACHE.write_text(json.dumps(cache), encoding="utf-8")   # yarıda kesilirse kaybolmaz
                log(f"  [{i}/{len(todo)}] {k}: val {r['val']:.4f}  G {r['gap']:+.3f}  {r['time']:.0f} sn "
                    f"(toplam {time.perf_counter() - t0:.0f} sn)")
    return [cache[key(c)] for c in cfgs]


# ---------- Test: varsayılan = orijinal ----------
if __name__ == "__main__":
    import trainer
    for name in ("en", "tr"):
        old, _ = trainer.train({"corpus": name, "max_steps": 60}, log=lambda s: None)
        cfg = {**BASE, "corpus": name, "steps": 60}
        torch.manual_seed(451)
        m, g = build(cfg), torch.Generator().manual_seed(451)
        opt = Adam(m.parameters(), lr=1e-3)
        for _ in range(60):
            X, Y = get_batch(data(name)["train"], 32, 64, g)
            opt.zero_grad()
            m(X, Y)[1].backward()
            opt.step()
        assert all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), m.state_dict().values()))
        print(f"[{name}] varsayılan GPTX = orijinal GPT (60 adım, bit bit aynı) ✓")
    m = build({**BASE, "tied": True, "d_ff": 128, "dropout": 0.5})
    X = data("en")["val"][:64][None]
    assert not torch.equal(m(X)[0], m(X)[0])                      # eğitimde dropout rastgele
    m.eval()
    assert torch.equal(m(X)[0], m(X)[0])                          # değerlendirmede kapalı
    from a7_analysis import count_params
    assert sum(p.numel() for p in m.parameters()) == count_params(65, d_ff=128, tied=True)
    c = {**BASE, "warmup": 10, "schedule": "cosine", "steps": 100}
    assert abs(lr_at(10, c) - 1e-3) < 1e-12 and abs(lr_at(100, c) - 1e-4) < 1e-12
    print("tying, d_ff, dropout, zamanlama ✓")
