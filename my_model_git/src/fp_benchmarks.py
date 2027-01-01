"""Ödev 6: Kayan nokta aritmetiği benchmark'ları (6.1 – 6.5)."""
import torch
from fractions import Fraction
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math
import torch.nn.functional as F
from model import gelu
from corpus import prepare
from ckpt_utils import load_model
from model import cross_entropy
import copy
import time
from model import GPT
from optim import Adam
from corpus import get_batch, encode
import csv



FIG = Path(__file__).parent / "figures"


# ad: (dtype, üs biti k_e, kesir biti k_f)
FORMATS = {
    "FP64": (torch.float64, 11, 52),
    "FP32": (torch.float32, 8, 23),
    "FP16": (torch.float16, 5, 10),
    "BF16": (torch.bfloat16, 8, 7),
}


def format_properties(k_e, k_f):
    """Bit sayılarından format özelliklerini türetir (L10 s.4)."""
    p = k_f + 1                          # gizli bit dahil hassasiyet
    e_max = 2 ** (k_e - 1) - 1
    e_min = 1 - e_max
    return {
        "p": p,
        "eps": 2.0 ** (1 - p),                          # makine epsilonu
        "u": 2.0 ** (-p),                               # birim yuvarlama
        "max": (2 - 2.0 ** (1 - p)) * 2.0 ** e_max,     # en büyük sonlu sayı
        "min_normal": 2.0 ** e_min,                     # en küçük normal sayı
        "min_subnormal": 2.0 ** (e_min - k_f),          # en küçük subnormal sayı
    }


# ---------- 6.1 (1. kısım): formatlar ----------
def run_6_1_formats():
    print(f"{'':6}{'p':>4}{'eps':>11}{'u':>11}{'en büyük':>12}"
          f"{'en küçük normal':>17}{'en küçük subnormal':>20}")
    for name, (dt, k_e, k_f) in FORMATS.items():
        P = format_properties(k_e, k_f)
        fi = torch.finfo(dt)

        # 1) Türettiğimiz değerler PyTorch'un değerleriyle aynı mı?
        assert P["eps"] == fi.eps and P["max"] == fi.max and P["min_normal"] == fi.tiny

        # 2) Bu değerler tanımlandıkları gibi davranıyor mu? (hesap dt formatında)
        one = torch.tensor(1.0, dtype=dt)
        assert one + torch.tensor(P["eps"], dtype=dt) > one          # 1 + eps: ayrı bir sayı
        assert one + torch.tensor(P["u"], dtype=dt) == one           # 1 + u: 1'e yuvarlanır
        sub = torch.tensor(P["min_subnormal"], dtype=dt)
        assert sub > 0                                                # en küçük subnormal > 0
        assert torch.tensor(P["min_subnormal"] / 2, dtype=dt) == 0   # yarısı -> 0 (alttan taşma)
        big = torch.tensor(P["max"], dtype=dt)
        assert torch.isinf(big * 2)                                   # max'ı aşınca -> ∞ (üstten taşma)

        print(f"{name:6}{P['p']:>4}{P['eps']:>11.3e}{P['u']:>11.3e}{P['max']:>12.3e}"
              f"{P['min_normal']:>17.3e}{P['min_subnormal']:>20.3e}")
    print("\n6.1 format testleri geçti ✓")

    # ---------- 6.1 (2. kısım): f(x) = (1 + x) - 1 ----------
def run_6_1_one_plus_x():
    ks = list(range(1, 19))
    results = {}
    print(f"{'k':>3} " + "".join(f"{n:>22}" for n in FORMATS))
    for k in ks:
        x_exact = Fraction(1, 10 ** k)                       # kesin 10^-k
        row = []
        for name, (dt, *_ ) in FORMATS.items():
            x = torch.tensor(10.0 ** -k, dtype=dt)           # x̂ = fl(x): girdi kuantizasyonu
            one = torch.tensor(1.0, dtype=dt)
            f = (one + x) - one                              # her işlemden sonra dt'ye yuvarlanır
            e_in = abs(Fraction(x.item()) - x_exact) / x_exact
            e_tot = abs(Fraction(f.item()) - x_exact) / x_exact
            results.setdefault(name, []).append((float(e_in), float(e_tot), f.item()))
            row.append(f"{f.item():>11.3e} ({float(e_tot):7.1e})")
        print(f"{k:>3} " + "".join(f"{r:>22}" for r in row))

    print()
    for name, (dt, k_e, k_f) in FORMATS.items():
        lost = next(k for k, (_, _, f) in zip(ks, results[name]) if f == 0.0)
        u = format_properties(k_e, k_f)["u"]
        print(f"{name}: ilk kaybolan artış k = {lost}   (u = {u:.2e})")

    # Grafik: göreli hata - k, ve teorik sınır u/x
    FIG.mkdir(exist_ok=True)
    plt.figure(figsize=(8, 5))
    for name, (dt, k_e, k_f) in FORMATS.items():
        u = format_properties(k_e, k_f)["u"]
        e_tot = [max(r[1], 1e-18) for r in results[name]]   # log eksende 0 gösterilemez
        line, = plt.semilogy(ks, e_tot, "o-", label=f"{name}")
        plt.semilogy(ks, [min(u * 10 ** k, 1) for k in ks], "--", color=line.get_color(), alpha=0.5)
    plt.axhline(1, color="gray", lw=0.8)
    plt.xlabel("k   (x = 10^-k)")
    plt.ylabel("göreli hata  |f̂ - x| / x")
    plt.title("(1 + x) - 1: iptal ve kaybolan artış (kesikli: teorik sınır u/x)")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_1_one_plus_x.png", dpi=150)
    print(f"grafik -> {FIG / 'fig_6_1_one_plus_x.png'}")

    # ---------- 6.2: iptal ve toplama sırası ----------
def run_6_2_cancellation():
    a, b, c = 1e8, 1.0, -1e8
    print(f"{'depolama':9}{'toplama':9}{'fl(a)':>14}{'(a+b)+c':>10}{'(a+c)+b':>10}")
    same = {}
    for name, (dt, *_) in FORMATS.items():
        A, Bv, C = (torch.tensor(v, dtype=dt) for v in (a, b, c))       # girdiler bu formatta saklanır
        for acc_name, acc in [("aynı", dt), ("FP32", torch.float32), ("FP64", torch.float64)]:
            if acc_name != "aynı" and torch.finfo(acc).bits <= torch.finfo(dt).bits:
                continue                                                 # sadece daha geniş toplama
            x, y, z = A.to(acc), Bv.to(acc), C.to(acc)                   # toplama bu formatta yapılır
            r1, r2 = ((x + y) + z).item(), ((x + z) + y).item()
            if acc_name == "aynı":
                same[name] = (r1, r2)
            print(f"{name:9}{acc_name:9}{A.item():>14.0f}{r1:>10}{r2:>10}")

    # Belgedeki beklenen değerler (aynı formatta toplama)
    assert same["FP64"] == (1, 1)
    assert same["FP32"] == (0, 1) and same["BF16"] == (0, 1)
    assert all(math.isnan(r) for r in same["FP16"])
    print("\n6.2 beklenen değerlerle uyuşuyor ✓")

def gamma_n(n, u):
    """L10 s.13: γ_n = nu / (1 - nu). nu >= 1 ise sınır tanımsız (garanti yok)."""
    return n * u / (1 - n * u) if n * u < 1 else float("inf")

    # ---------- 6.3: matris çarpımı ----------
def rel_fro(Y, Y_ref):
    """Göreli Frobenius hatası (referans normu 0 ise mutlak hata)."""
    Y, Y_ref = Y.double(), Y_ref.double()
    ref = torch.linalg.norm(Y_ref)
    err = torch.linalg.norm(Y - Y_ref)
    return (err / ref).item() if ref > 0 else err.item()


def matmul_policies(X, W, dt):
    """X, W: FP64.  ->  dt'de saklanan girdilerle 4 politikada XW (hepsi FP64'e çevrilmiş)."""
    Xq, Wq = X.to(dt), W.to(dt)                                   # depolama: dt'ye yuvarlama
    acc = torch.zeros(X.shape[0], W.shape[1], dtype=dt)
    for k in range(X.shape[1]):                                   # dt'de sıralı toplama:
        acc = acc + Xq[:, k:k + 1] * Wq[k:k + 1, :]               # çarpım ve toplam ayrı yuvarlanır
    return {
        "girdi": Xq.double() @ Wq.double(),                       # FP64 referans toplama
        "FP32 top.": (Xq.float() @ Wq.float()).to(dt).double(),   # FP32 toplama, çıktı dt
        "düşük top.": acc.double(),                               # emülasyon
        "native": (Xq @ Wq).double(),                             # PyTorch'un kendi çarpımı
    }


def run_6_3_matmul_random():
    # (a) Belgedeki 2x2 örnek, kesin sonuçla karşılaştırma
    X = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    W = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float64)
    exact = [[Fraction(7, 10), Fraction(1)], [Fraction(3, 2), Fraction(11, 5)]]
    print("2x2 örnek:  XW = [[0.7, 1.0], [1.5, 2.2]]")
    for name, (dt, *_) in FORMATS.items():
        Y = X.to(dt) @ W.to(dt)
        err = max(abs(Fraction(Y[i, j].item()) - exact[i][j]) for i in range(2) for j in range(2))
        print(f"  {name}: {[[round(v, 6) for v in r] for r in Y.double().tolist()]}   "
              f"en büyük mutlak hata = {float(err):.2e}")
        assert float(err) < 0.02                                  # her format ayrı; BF16 için bile u mertebesinde

    # (b) Rastgele kare matrisler, seed 451
    ns = [16, 64, 128, 256]
    g = torch.Generator().manual_seed(451)
    res = {}
    print(f"\n{'n':>4} {'format':6}" + "".join(f"{p:>13}" for p in ["girdi", "FP32 top.", "düşük top.", "native"])
              + f"{'γ_n':>11}")
    for n in ns:
        X = torch.randn(n, n, generator=g, dtype=torch.float64)
        W = torch.randn(n, n, generator=g, dtype=torch.float64) / math.sqrt(n)
        Y64 = X @ W                                               # FP64 referans
        for name in ("FP32", "FP16", "BF16"):
            dt, k_e, k_f = FORMATS[name]
            u = format_properties(k_e, k_f)["u"]
            errs = {p: rel_fro(Y, Y64) for p, Y in matmul_policies(X, W, dt).items()}
            res[(name, n)] = errs
            print(f"{n:>4} {name:6}" + "".join(f"{e:>13.2e}" for e in errs.values())
                  + f"{gamma_n(n, u):>11.2e}")

    save_csv("a6_3_random", [dict(dtype=d, n=n, **v) for (d,n),v in res.items()])
    # Grafik: hata - iç boyut n

    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    for ax, name in zip(axes, ("FP32", "FP16", "BF16")):
        dt, k_e, k_f = FORMATS[name]
        u = format_properties(k_e, k_f)["u"]
        for p, style in [("girdi", "o-"), ("FP32 top.", "s-"), ("düşük top.", "^-"), ("native", "x--")]:
            ax.loglog(ns, [res[(name, n)][p] for n in ns], style, label=p)
        ax.loglog(ns, [u] * len(ns), ":", color="gray", label="u")
        ax.loglog(ns, [math.sqrt(n) * u for n in ns], "-.", color="gray", label="√n·u")
        ax.set_title(name)
        ax.set_xlabel("iç boyut n")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("göreli Frobenius hatası (FP64'e göre)")
    axes[0].legend(fontsize=8)
    plt.suptitle("6.3: XW çarpımı, depolama ve toplama hassasiyeti ayrı")
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_3_matmul_random.png", dpi=150)
    print(f"\ngrafik -> {FIG / 'fig_6_3_matmul_random.png'}")



@torch.no_grad()
def gpt_operands(model, X):
    """FP64 modelden gerçek çarpım girdileri. -> {ad: (A_listesi, B_listesi, iç boyut)}"""
    m = model.double()
    blk = m.blocks[0]
    V, d = m.W_E.shape
    H = m.embed(X)                                        # (B, T, d)
    U = blk.ln1(H)
    Q, K, _ = (U @ blk.attn.W_qkv).split(d, dim=-1)
    R = H + blk.attn(U)                                   # ilk residual
    G = gelu(blk.ln2(R) @ blk.ffn.W1 + blk.ffn.b1)        # (B, T, 4d)
    Hl = H
    for b in m.blocks:
        Hl = b(Hl)
    Hf = m.ln_f(Hl)                                       # final LN çıktısı
    O = F.one_hot(X, V).double()
    flat = lambda t: t.reshape(-1, t.shape[-1])
    return {
        "embedding O·W_E": ([flat(O)], [m.W_E], V),
        "QKV U·W_qkv": ([flat(U)], [blk.attn.W_qkv], d),
        "skor Q·Kᵀ": (list(Q), [k.T for k in K], d),      # her dizi ayrı (T x T)
        "FFN g(J)·W2": ([flat(G)], [blk.ffn.W2], 4 * d),
        "logit H·W_voc": ([flat(Hf)], [m.W_voc], d),
    }


def run_6_3_matmul_gpt():
    POL = ["girdi", "FP32 top.", "düşük top.", "native"]
    results = {}
    for tag, corpus in (("E0", "en"), ("T0", "tr")):
        c = prepare(corpus)
        model, *_ = load_model(f"runs/{tag}/final.pt")
        X = c["val"][: 8 * 64].view(8, 64)                    # sabit girdi: ilk 8 val penceresi
        ops = gpt_operands(model, X)
        print(f"\n[{tag}]  {'çarpım':18}{'n':>5} {'format':6}" + "".join(f"{p:>13}" for p in POL)
              + f"{'max|A|':>9}{'max|B|':>9}")
        for op, (As, Bs, n) in ops.items():
            Y64 = torch.cat([A @ B for A, B in zip(As, Bs)])  # FP64 referans
            # Baseline has one 64-wide head. Scale both sides in FP64 to isolate product error.
            factor = 1 / math.sqrt(n) if op.startswith("skor ") else 1.0
            Y64 = Y64 * factor
            amax = max(A.abs().max().item() for A in As)
            bmax = max(B.abs().max().item() for B in Bs)
            for name in ("FP32", "FP16", "BF16"):
                dt = FORMATS[name][0]
                parts = [matmul_policies(A, B, dt) for A, B in zip(As, Bs)]
                errs = {p: rel_fro(torch.cat([q[p] for q in parts]) * factor, Y64) for p in POL}
                results[(tag, op, name)] = errs
                print(f"      {op:18}{n:>5} {name:6}" + "".join(f"{errs[p]:>13.2e}" for p in POL)
                      + f"{amax:>9.2f}{bmax:>9.2f}")

    save_csv("a6_3_gpt", [dict(model=m, operation=o, dtype=d, **v) for (m,o,d),v in results.items()])
    # Grafik: her korpus ve format için, çarpımlara göre gruplanmış çubuklar
    FIG.mkdir(exist_ok=True)
    op_names = list(ops)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharey="col")
    for i, tag in enumerate(("E0", "T0")):
        for j, name in enumerate(("FP32", "FP16", "BF16")):
            ax = axes[i][j]
            w = 0.2
            for k, p in enumerate(POL):
                vals = [results[(tag, op, name)][p] for op in op_names]
                ax.bar([x + (k - 1.5) * w for x in range(len(op_names))], vals, w, label=p)
            u = format_properties(*FORMATS[name][1:])["u"]
            ax.axhline(u, ls=":", color="gray", label="u")
            ax.set_yscale("log")
            ax.set_xticks(range(len(op_names)))
            ax.set_xticklabels([o.split()[0] for o in op_names], fontsize=8)
            ax.set_title(f"{tag} – {name}")
            ax.grid(alpha=0.3, axis="y")
    axes[0][0].set_ylabel("göreli Frobenius hatası")
    axes[1][0].set_ylabel("göreli Frobenius hatası")
    axes[0][0].legend(fontsize=8)
    plt.suptitle("6.3: modelin gerçek çarpımları (aynı FP64 girdiler, sadece incelenen çarpım değişiyor)")
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_3_matmul_gpt.png", dpi=150)
    print(f"\ngrafik -> {FIG / 'fig_6_3_matmul_gpt.png'}")



    # ---------- 6.4: kararlı softmax ve cross-entropy ----------
def softmax_naive(s):
    e = torch.exp(s)
    return e / e.sum(-1, keepdim=True)


def softmax_stable(s):
    e = torch.exp(s - s.max(-1, keepdim=True).values)          # bütün üsler <= 0
    return e / e.sum(-1, keepdim=True)


def ce_naive(s, y):
    return -torch.log(softmax_naive(s)[y])                     # önce p_y, sonra log


def ce_stable(s, y):
    m = s.max()
    return (m - s[y]) + torch.log(torch.exp(s - m).sum())     # L10 s.9: önce (m - s_y), sonra log terimi

def overflow_counts(scores, method):
    # A finite exponential can still participate in an overflowing row sum.
    if method == "kararlı":
        scores = scores - scores.amax(-1, keepdim=True)
    exp = scores.exp()
    return dict(exp_inf=exp.isinf().sum().item(), sum_inf=exp.sum(-1).isinf().sum().item())


def softmax_report(s64, dt, y, p_ref, l_ref):
    """s64: orijinal FP64 logitler. dt'ye çevirip naif/kararlı softmax'ı ölçer."""
    s = s64.to(dt)                                              # girdi kuantizasyonu
    q_ref = softmax_stable(s.double())                          # kuantize girdinin FP64 sonucu
    out = {}
    for meth, sm, ce in (("naif", softmax_naive, ce_naive), ("kararlı", softmax_stable, ce_stable)):
        p = sm(s).double()
        loss = ce(s, y).double().item()
        finite = torch.isfinite(p).all().item()
        out[meth] = {
            "p": p.tolist(), **overflow_counts(s, meth),
            "toplam": (p - p_ref).abs().max().item() if finite else float("nan"),
            "aritmetik": (p - q_ref).abs().max().item() if finite else float("nan"),
            "norm": abs(p.sum().item() - 1) if finite else float("nan"),
            "sonsuz/NaN": (~torch.isfinite(p)).sum().item(),
            "alttan taşma": ((p == 0) & (p_ref > 0)).sum().item(),
            "kayıp": loss,
            "kayıp hatası": abs(loss - l_ref) if math.isfinite(loss) else float("nan"),
        }
    return out


def run_6_4_softmax_examples():
    CASES = [(1, 2, 3), (100, 101, 102), (1000, 1001, 1002),
             (-1000, -999, -998), (0, 0, 0), (-100, 0, 100)]
    y = 2                                                       # belgedeki "hedef indeks 3" (0'dan sayınca 2)
    examples = []
    for case in CASES:
        s64 = torch.tensor(case, dtype=torch.float64)
        p_ref, l_ref = softmax_stable(s64), ce_stable(s64, y).item()
        print(f"\nlogitler {case}:  referans p = {[round(v, 6) for v in p_ref.tolist()]},  kayıp = {l_ref:.6f}")
        print(f"  {'format':6}{'yöntem':9}{'p':>30}{'kayıp':>11}{'toplam':>10}{'aritm.':>10}"
              f"{'|Σp-1|':>10}{'∞/NaN':>6}{'0':>3}")
        for name, (dt, *_) in FORMATS.items():
            for meth, r in softmax_report(s64, dt, y, p_ref, l_ref).items():
                examples.append(dict(logits=case, dtype=name, method=meth, **r))
                p_str = "[" + ", ".join(f"{v:.4g}" for v in r["p"]) + "]"
                print(f"  {name:6}{meth:9}{p_str:>30}{r['kayıp']:>11.4g}{r['toplam']:>10.1e}"
                      f"{r['aritmetik']:>10.1e}{r['norm']:>10.1e}{r['sonsuz/NaN']:>6}{r['alttan taşma']:>3}")

    save_csv("a6_4_examples", examples)
    # Belgedeki referans değerler (ilk dört örnek, FP64 kararlı)
    for case in CASES[:4]:
        s64 = torch.tensor(case, dtype=torch.float64)
        p = softmax_stable(s64)
        assert torch.allclose(p, torch.tensor([0.090031, 0.244728, 0.665241], dtype=torch.float64), atol=1e-6)
        assert abs(ce_stable(s64, y).item() - 0.407606) < 1e-6

    print("\nbelgedeki referans olasılıklar ve kayıp (0.407606) ✓")
        # Hedefin olasılığı çok küçükken kayıp: (-100, 0, 100), hedef indeks 0 -> gerçek kayıp 200
    s64 = torch.tensor([-100.0, 0.0, 100.0], dtype=torch.float64)
    print(f"\n(-100, 0, 100), hedef 0:  gerçek kayıp = {ce_stable(s64, 0).item():.4f}")
    for name, (dt, *_) in FORMATS.items():
        s = s64.to(dt)
        print(f"  {name}: naif {ce_naive(s, 0).item():>9.4g}   kararlı {ce_stable(s, 0).item():>9.4g}")

    # Grafik: logitler kaydırıldıkça hata, s = (1,2,3) + c
    shifts = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
    base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    p_ref, l_ref = softmax_stable(base), ce_stable(base, y).item()  # kaydırmadan bağımsız gerçek cevap
    FIG.mkdir(exist_ok=True)
    plt.figure(figsize=(9, 5.5))
    for name, (dt, *_) in FORMATS.items():
        tot = {m: [] for m in ("naif", "kararlı")}
        for c in shifts:
            r = softmax_report(base + c, dt, y, p_ref, l_ref)
            for m in tot:
                v = r[m]["toplam"]
                tot[m].append(1.0 if math.isnan(v) else max(v, 1e-17))   # ∞/NaN -> grafiğin tepesine
        line, = plt.loglog(shifts, tot["kararlı"], "o-", label=f"{name} kararlı")
        plt.loglog(shifts, tot["naif"], "x--", color=line.get_color(), label=f"{name} naif")
    plt.axhline(1.0, color="gray", lw=0.8)
    plt.text(1.1, 1.3, "∞ / NaN", color="gray")
    plt.xlabel("kaydırma c   (logitler = (1, 2, 3) + c)")
    plt.ylabel("olasılıkların en büyük mutlak hatası")
    plt.title("6.4: naif ve kararlı softmax, kaydırmaya göre")
    plt.legend(fontsize=8, ncol=2, loc="center right")
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_4_softmax_shift.png", dpi=150)
    print(f"grafik -> {FIG / 'fig_6_4_softmax_shift.png'}")



@torch.no_grad()
def gpt_scores_logits(model, X):
    """FP64'te maskesiz attention skorları (her blok) ve vocabulary logitleri."""
    m = model.double()
    assert m.blocks[0].attn.n_head == 1, "bu fonksiyon tek başlı model (E0/T0) için"
    H = m.embed(X)
    scores = []
    for blk in m.blocks:
        U = blk.ln1(H)
        d = U.shape[-1]
        Q, K, _ = (U @ blk.attn.W_qkv).split(d, dim=-1)
        scores.append(Q @ K.transpose(-2, -1) / math.sqrt(d))    # (B, T, T), maske yok
        H = blk(H)
    return scores, m.ln_f(H) @ m.W_voc                            # logitler (B, T, V)


def ce_rows(Z, y, how):
    """Satır satır cross-entropy (dt'de). 'model_dt' dışında ortalama FP64'te alınır."""
    if how == "model_dt":                                         # model.py'nin kendisi: ortalama da dt'de
        return cross_entropy(Z, y).double().item()
    if how == "naif":
        l = -torch.log(softmax_naive(Z).gather(-1, y[..., None]))
    elif how == "kararlı":                                        # (m - z_y) + log Σ e^(z - m)
        mx = Z.max(-1, keepdim=True).values
        l = (mx - Z.gather(-1, y[..., None])) + torch.log(torch.exp(Z - mx).sum(-1, keepdim=True))
    else:                                                         # "model": model.py'nin sırası, logsumexp - z_y
        l = torch.logsumexp(Z, -1, keepdim=True) - Z.gather(-1, y[..., None])
    return l.double().mean().item()


def run_6_4_softmax_gpt():
    measurements, vocab = [], []
    T = 64
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    allowed = ~future
    print("maske -1e9 her formatta:", {n: torch.tensor(-1e9, dtype=dt).item() for n, (dt, *_) in FORMATS.items()})
    print("tamamen maskelenmiş satır sayısı:", future.all(-1).sum().item())    # causal maskede 0

    for tag, corpus in (("E0", "en"), ("T0", "tr")):
        c = prepare(corpus)
        model, *_ = load_model(f"runs/{tag}/final.pt")
        X = c["val"][: 8 * T].view(8, T)
        Y = c["val"][1: 8 * T + 1].view(8, T)
        scores, logits = gpt_scores_logits(model, X)

        # (a) Attention softmax
        print(f"\n[{tag}] attention  {'blok':5}{'format':7}{'yöntem':9}{'izinli hata':>12}{'yasak max':>11}"
              f"{'|Σ-1| max':>11}{'∞/NaN':>7}{'0':>5}{'max skor':>10}")
        M64 = torch.zeros(T, T, dtype=torch.float64).masked_fill(future, -torch.inf)
        for l, S in enumerate(scores):
            A_ref = softmax_stable(S + M64)
            smax = S.masked_select(allowed.expand_as(S)).max().item()
            for name, (dt, *_) in FORMATS.items():
                if name == "FP64":
                    continue
                Sm = S.to(dt) + M64.to(dt)                         # maske de dt'de
                for meth, sm in (("naif", softmax_naive), ("kararlı", softmax_stable)):
                    A = sm(Sm).double()
                    fin = torch.isfinite(A).all().item()
                    err = (A - A_ref).abs().masked_select(allowed.expand_as(A)).max().item() if fin else float("nan")
                    forb = A.masked_select(future.expand_as(A)).abs().max().item() if fin else float("nan")
                    rows = (A.sum(-1) - 1).abs().max().item() if fin else float("nan")
                    nonf = (~torch.isfinite(A)).sum().item()
                    under = ((A == 0) & (A_ref > 0) & allowed).sum().item()
                    measurements.append(dict(model=tag, block=l+1, dtype=name, method=meth,
                        max_error=err, forbidden=forb, norm=rows, nonfinite=nonf, underflow=under, **overflow_counts(Sm, meth)))
                    print(f"             {l + 1:<5}{name:7}{meth:9}{err:>12.2e}{forb:>11.1e}{rows:>11.1e}"
                          f"{nonf:>7}{under:>5}{smax:>10.2f}")

        # (b) Vocabulary softmax ve cross-entropy
        P_ref = softmax_stable(logits)
        L_ref = ce_rows(logits, Y, "kararlı")
        print(f"\n[{tag}] logitler (max |Λ| = {logits.abs().max().item():.2f}),  FP64 kayıp = {L_ref:.6f}")
        print(f"             {'format':7}{'p hatası (kararlı)':>20}{'|Σp-1|':>10}{'naif CE':>12}{'kararlı CE':>12}{'model CE':>12}{'model_dt CE':>13}")
        for name, (dt, *_) in FORMATS.items():
            if name == "FP64":
                continue
            Z = logits.to(dt)
            P = softmax_stable(Z).double()
            print(f"             {name:7}{(P - P_ref).abs().max().item():>20.2e}{(P.sum(-1) - 1).abs().max().item():>10.1e}"
                  + "".join(f"{ce_rows(Z, Y, h) - L_ref:>+12.2e}" for h in ("naif", "kararlı", "model", "model_dt")))

        # (c) Kasıtlı olarak ölçeklenmiş/kaydırılmış logitler: α·Λ + c
        print(f"\n[{tag}] zorlanmış logitler α·Λ + c   (değerler: kaybın FP64'e göre farkı; nan/inf = çöktü)")
        print(f"             {'α':>4}{'c':>6} {'format':7}{'naif CE':>12}{'kararlı CE':>12}{'model CE':>12}{'model_dt CE':>13}")
        for a, sh in ((1, 0), (1, 100), (1, 1000), (10, 0), (100, 0)):
            Zs = a * logits + sh
            ref = softmax_stable(Zs)
            Lr = ce_rows(Zs, Y, "kararlı")
            for name, (dt, *_) in FORMATS.items():
                if name == "FP64":
                    continue
                Z = Zs.to(dt)
                rounded = softmax_stable(Z.double())
                for method, fn in (("naif", softmax_naive), ("kararlı", softmax_stable)):
                    prob = fn(Z).double()
                    vocab.append(dict(model=tag, scale=a, shift=sh, dtype=name, method=method,
                        max_error=(prob-ref).abs().max().item(), arithmetic=(prob-rounded).abs().max().item(),
                        norm=(prob.sum(-1)-1).abs().max().item(), nonfinite=(~prob.isfinite()).sum().item(),
                        underflow=((prob==0)&(ref>0)).sum().item(), ce_ref=Lr,
                        delta_ce=ce_rows(Z,Y,method)-Lr, **overflow_counts(Z, method)))
                print(f"             {a:>4}{sh:>6} {name:7}"
                      + "".join(f"{ce_rows(Z, Y, h) - Lr:>+12.2e}" for h in ("naif", "kararlı", "model", "model_dt")))


    save_csv("a6_4_attention", measurements)
    save_csv("a6_4_vocab", vocab)

# ---------- 6.5: hassasiyetle eğitim ----------
F64, F32, F16, B16 = torch.float64, torch.float32, torch.float16, torch.bfloat16
POLICIES = {   # ad: (ağırlık/Adam formatı, hesap formatı, karma mı, loss scaling)
    "FP64": (F64, F64, False, False),
    "FP32": (F32, F32, False, False),
    "BF16": (B16, B16, False, False),
    "FP16": (F16, F16, False, False),
    "MIX-BF16": (F32, B16, True, False),
    "MIX-FP16": (F32, F16, True, True),
}
A6_DIR = Path(__file__).parent / "runs" / "a6"
CKPT_STEPS = (0, 10, 50, 100)


def _grad(p):
    """backward() sonrası bir parametrenin gradyanı. None ise parametre hesaba katılmamıştır."""
    assert p.grad is not None, "gradyan yok: parametre hesap grafiğinde değil"
    return p.grad


def train_precision(c, policy, init_state, steps=100, B=32, T=64, seed=451):
    """Aynı başlangıç (init_state, FP64) ve aynı batch'lerle 'steps' adım eğitim."""
    p_dt, c_dt, mixed, scaling = POLICIES[policy]
    master = GPT(c["V"]).to(p_dt)
    master.load_state_dict({k: v.to(p_dt) for k, v in init_state.items()})    # FP64 -> p_dt
    compute = copy.deepcopy(master).to(c_dt) if mixed else None
    opt = Adam(master.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)                                    # aynı batch sırası
    scale = 2.0 ** 12 if scaling else 1.0
    good = skipped = nonfinite = 0
    snaps = {0: {k: v.double().clone() for k, v in master.state_dict().items()}}
    hist, times = [], []

    for step in range(1, steps + 1):
        X, Y = get_batch(c["train"], B, T, g)
        t0 = time.perf_counter()
        if mixed:
            assert compute is not None                                         # karma politikada her zaman var
            with torch.no_grad():
                for pc, pm in zip(compute.parameters(), master.parameters()):
                    pc.copy_(pm)                                               # FP32 -> düşük kopya
            logits, _ = compute(X)
            loss = cross_entropy(logits.float(), Y)                            # kayıp FP32'de
            for p in compute.parameters():
                p.grad = None
            (loss * scale).backward()
            grads = [_grad(p).float() / scale for p in compute.parameters()]     # FP32'de geri ölçekle
        else:
            _, loss = master(X, Y)
            opt.zero_grad()
            loss.backward()
            grads = [_grad(p) for p in master.parameters()]

        finite = all(torch.isfinite(gr).all().item() for gr in grads)
        gnorm = math.sqrt(sum((gr.double() ** 2).sum().item() for gr in grads)) if finite else float("nan")
        if not finite:
            nonfinite += 1
        if scaling and not finite:                                             # dinamik loss scaling
            scale /= 2
            skipped += 1
        else:
            if mixed:
                for pm, gr in zip(master.parameters(), grads):
                    pm.grad = gr
            opt.step()
            if scaling:
                good += 1
                if good % 50 == 0:
                    scale *= 2
        times.append(time.perf_counter() - t0)
        hist.append((step, loss.item(), gnorm))
        if step in CKPT_STEPS:
            snaps[step] = {k: v.double().clone() for k, v in master.state_dict().items()}

    n = sum(p.numel() for p in master.parameters())
    b = lambda dt: torch.finfo(dt).bits // 8
    mem = n * 4 * b(p_dt) + (n * 2 * b(c_dt) if mixed else 0)                  # w, g, m, v (+ kopya, grad)
    return {"hist": hist, "snaps": snaps, "nonfinite": nonfinite, "skipped": skipped, "scale": scale,
            "step_ms": 1000 * sorted(times[5:])[len(times[5:]) // 2],           # ilk 5 adım hariç medyan
            "mem_MB": mem / 2 ** 20}


@torch.no_grad()
def eval_policy(state64, c, policy, n_win=64, T=64):
    """FP64 ağırlıkları politikanın hesap formatına çevirip ilk n_win val penceresinde ölçer."""
    _, c_dt, _, _ = POLICIES[policy]
    m = GPT(c["V"]).to(c_dt)
    m.load_state_dict({k: v.to(c_dt) for k, v in state64.items()})
    X = c["val"][: n_win * T].view(n_win, T)
    Y = c["val"][1: n_win * T + 1].view(n_win, T)
    logits, _ = m(X)
    lg = logits.double()
    loss = cross_entropy(lg, Y).item() if torch.isfinite(lg).all() else float("nan")
    acc = (lg.argmax(-1) == Y).double().mean().item() if lg.isfinite().all() else math.nan
    return loss, acc


def run_6_5_training():
    torch.use_deterministic_algorithms(True)
    A6_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for tag, corpus in (("E0", "en"), ("T0", "tr")):
        c = prepare(corpus)
        torch.manual_seed(451)
        init_state = {k: v.double().clone() for k, v in GPT(c["V"]).state_dict().items()}   # FP32 çekilişi, FP64 saklama
        torch.save(init_state, A6_DIR / f"{tag}_init_fp64.pt")
        print(f"\n[{tag}]  100 adım, seed 451, B=32, T=64, Adam(η=1e-3)")
        print(f"  {'politika':10}{'kayıp@1':>9}{'kayıp@100':>10}{'val':>8}{'val acc':>9}{'|g|@100':>9}"
              f"{'∞/NaN adım':>11}{'atlanan':>8}{'S son':>8}{'ms/adım':>9}{'bellek MiB':>10}")
        for pol in POLICIES:
            r = train_precision(c, pol, init_state)
            torch.save({"snaps": r["snaps"], "chars": c["chars"], "policy": pol},
                       A6_DIR / f"{tag}_{pol}.pt")
            r["val"], r["acc"] = eval_policy(r["snaps"][100], c, pol)
            results[(tag, pol)] = r
            h = r["hist"]
            print(f"  {pol:10}{h[0][1]:>9.4f}{h[-1][1]:>10.4f}{r['val']:>8.4f}{r['acc']:>9.4f}{h[-1][2]:>9.3f}"
                  f"{r['nonfinite']:>11}{r['skipped']:>8}{r['scale']:>8.0f}{r['step_ms']:>9.2f}{r['mem_MB']:>10.2f}")

    save_csv("a6_5_training", [
        dict(model=m, policy=d, train=r["hist"][-1][1], grad_norm=r["hist"][-1][2],
             val=r["val"], accuracy=r["acc"], nonfinite_steps=r["nonfinite"],
             skipped=r["skipped"], step_ms=r["step_ms"], persistent_MiB=r["mem_MB"])
        for (m,d),r in results.items()])

    # Grafikler: kayıp - adım, gradyan normu - adım, süre ve bellek çubukları
    FIG.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for j, tag in enumerate(("E0", "T0")):
        for pol in POLICIES:
            h = results[(tag, pol)]["hist"]
            axes[0][j].plot([s for s, _, _ in h], [l for _, l, _ in h], label=pol, lw=1.2)
            axes[1][j].semilogy([s for s, _, _ in h], [gn for _, _, gn in h], label=pol, lw=1.2)
        axes[0][j].set_title(f"{tag}: eğitim kaybı (güncellemeden önce)")
        axes[1][j].set_title(f"{tag}: gradyan normu ‖∇L‖₂ (ölçeklemeden önce)")
        axes[1][j].set_xlabel("güncelleme")
        for ax in (axes[0][j], axes[1][j]):
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_5_training.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pols = list(POLICIES)
    for k, (key, title) in enumerate((("step_ms", "adım başına süre (ms, medyan)"),
                                      ("mem_MB", "kalıcı durum belleği (MiB)"))):
        for j, tag in enumerate(("E0", "T0")):
            axes[k].bar([x + (j - 0.5) * 0.4 for x in range(len(pols))],
                        [results[(tag, p)][key] for p in pols], 0.4, label=tag)
        axes[k].set_xticks(range(len(pols)))
        axes[k].set_xticklabels(pols, fontsize=8)
        axes[k].set_title(title)
        axes[k].grid(alpha=0.3, axis="y")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_5_cost.png", dpi=150)
    print(f"\ngrafikler -> {FIG / 'fig_6_5_training.png'}, {FIG / 'fig_6_5_cost.png'}")




    # ---------- 6.5 (a): sabit checkpoint'te çıkarım ve gradyan ----------
PROMPTS = {"E0": "To be, or not to be", "T0": "Samsun\u2019a çıktım"}
RES = Path(__file__).parent / "results"


def save_csv(name, rows):
    """rows: aynı anahtarlı sözlüklerin listesi -> results/<name>.csv (rapor tabloları için)"""
    RES.mkdir(exist_ok=True)
    with open(RES / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cast_model(state64, V, policy):
    """cast_q(θ64): FP64 ağırlıklar -> (karma ise önce FP32 ana kopya) -> hesap formatı."""
    p_dt, c_dt, _, _ = POLICIES[policy]
    m = GPT(V).to(c_dt)
    m.load_state_dict({k: v.to(p_dt).to(c_dt) for k, v in state64.items()})
    return m


def infer(m, X, Y, policy):
    """İleri geçiş. Karma politikada softmax ve kayıp FP32'de, diğerlerinde hesap formatında."""
    with torch.no_grad():
        Z, _ = m(X)
        Zs = Z.float() if POLICIES[policy][2] else Z
        return Z.double(), softmax_stable(Zs).double(), cross_entropy(Zs[:, :-1], Y).item()


def grad_vector(m, X, Y, policy):
    """Tek batch'te bütün parametrelerin gradyanı, tek FP64 vektör (güncelleme yok)."""
    _, _, mixed, scaling = POLICIES[policy]
    S = 2.0 ** 12 if scaling else 1.0
    m.zero_grad(set_to_none=True)
    Z, _ = m(X)
    (cross_entropy(Z.float() if mixed else Z, Y) * S).backward()
    return torch.cat([_grad(p).double().flatten() / S for p in m.parameters()])


def median_ms(fn, warmup=20, reps=200):
    ts = []
    for i in range(warmup + reps):
        t0 = time.perf_counter()
        fn()
        if i >= warmup:
            ts.append(time.perf_counter() - t0)
    return 1000 * sorted(ts)[reps // 2]


def run_6_5_inference():
    torch.use_deterministic_algorithms(True)
    rows = []
    for tag, corpus in (("E0", "en"), ("T0", "tr")):
        c = prepare(corpus)
        ids = encode(PROMPTS[tag], c["stoi"])[None]                       # (1, n): sabit girdi
        Yp = ids[:, 1:]                                                   # hedef: bir sonraki karakter
        Xg, Yg = get_batch(c["train"], 32, 64, torch.Generator().manual_seed(451))
        states = torch.load(A6_DIR / f"{tag}_FP64.pt")["snaps"]           # C0..C3: FP64 koşusu
        final = load_model(f"runs/{tag}/final.pt")[0].state_dict()        # ek nokta: tam eğitilmiş model
        states = {**states, "son": {k: v.double() for k, v in final.items()}}
        print(f"\n[{tag}] girdi {PROMPTS[tag]!r}")
        print(f"  {'k':>4} {'politika':9}{'E_q':>10}{'max|Δp|':>10}{'kayıp':>9}{'Δkayıp':>10}{'token':>7}"
              f"{'grad hata':>11}{'grad 0':>8}{'∞/NaN':>7}{'ms':>7}{'MiB':>6}")
        for k, st in states.items():
            ref = cast_model(st, c["V"], "FP64")
            Z64, P64, l64 = infer(ref, ids, Yp, "FP64")
            g64 = grad_vector(ref, Xg, Yg, "FP64")
            for pol in POLICIES:
                m = cast_model(st, c["V"], pol)
                Z, P, loss = infer(m, ids, Yp, pol)
                g = grad_vector(m, Xg, Yg, pol)
                r = {
                    "model": tag, "k": k, "policy": pol,
                    "E_q": rel_fro(Z, Z64), "p_rel": rel_fro(P, P64), "dp_max": (P - P64).abs().max().item(),
                    "loss": loss, "dloss": loss - l64,
                    "token": c["chars"][int(Z[0, -1].argmax())],
                    "grad_err": rel_fro(g, g64),
                    "grad_zero": ((g == 0) & (g64 != 0)).sum().item(),    # alttan taşan bileşenler
                    "nonfinite": (~torch.isfinite(Z)).sum().item() + (~torch.isfinite(g)).sum().item(),
                    "ms": median_ms(lambda: infer(m, ids, Yp, pol)),
                    "MB": sum(p.numel() * p.element_size() for p in m.parameters()) / 2 ** 20,
                }
                rows.append(r)
                print(f"  {k:>4} {pol:9}{r['E_q']:>10.2e}{r['dp_max']:>10.2e}{loss:>9.4f}{r['dloss']:>+10.1e}"
                      f"{r['token']!r:>7}{r['grad_err']:>11.2e}{r['grad_zero']:>8}{r['nonfinite']:>7}"
                      f"{r['ms']:>7.2f}{r['MB']:>6.2f}")
            assert rel_fro(infer(ref, ids, Yp, "FP64")[0], Z64) == 0      # referans tekrarlanabilir
    save_csv("a6_5_inference", rows)

    pols = [p for p in POLICIES if p != "FP64"]
    get = lambda tag, pol, key: [r[key] for r in rows if r["model"] == tag and r["policy"] == pol]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for j, tag in enumerate(("E0", "T0")):
        for i, (key, title) in enumerate((("E_q", "relative logit error E_q"),
                                          ("grad_err", "relative gradient error"))):
            ax = axes[i][j]
            for pol in pols:                                              # karma: kesikli, içi boş işaret
                mix = POLICIES[pol][2]
                ax.semilogy(range(5), get(tag, pol, key), "s--" if mix else "o-",
                            mfc="none" if mix else None, ms=9 if mix else 5, label=pol)
            ax.set_title(f"{tag}: {title}")
            ax.set_xticks(range(5))
            ax.set_xticklabels(["C0 (0)", "C1 (10)", "C2 (50)", "C3 (100)", "final"])
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("checkpoint (updates)")
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_5_inference_error.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in zip(axes, ("ms", "MB"), ("inference time per forward pass (ms, C3)",
                                                   "weight memory (MiB)")):
        for j, tag in enumerate(("E0", "T0")):
            ax.bar([x + (j - 0.5) * 0.4 for x in range(len(POLICIES))],
                   [get(tag, p, key)[3] for p in POLICIES], 0.4, label=tag)
        ax.set_xticks(range(len(POLICIES)))
        ax.set_xticklabels(POLICIES, fontsize=8)
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_5_inference_cost.png", dpi=150)
    print("\n6.5(a) bitti ✓  tablo -> results/a6_5_inference.csv, grafikler -> fig_6_5_inference_*.png")




# ---------- 6.5 (b): bağımsız eğitim koşularının FP64'ten ayrışması ----------
def flat_state(st):
    return torch.cat([v.double().flatten() for v in st.values()])


def run_6_5_divergence():
    torch.use_deterministic_algorithms(True)
    rows = []
    for tag, corpus in (("E0", "en"), ("T0", "tr")):
        c = prepare(corpus)
        X = c["val"][:8 * 64].view(8, 64)                                 # sabit girdi: ilk 8 val penceresi
        runs = {p: torch.load(A6_DIR / f"{tag}_{p}.pt")["snaps"] for p in POLICIES}
        w0 = flat_state(runs["FP64"][0])
        print(f"\n[{tag}]  {'k':>4} {'politika':9}{'D_w':>10}{'D_yol':>10}{'D_logit':>10}{'E_q':>10}{'D/E':>9}{'NaN ağırlık':>13}")
        for k in CKPT_STEPS:
            ref = runs["FP64"][k]
            w64 = flat_state(ref)
            Z64 = cast_model(ref, c["V"], "FP64")(X)[0].detach()
            for pol in POLICIES:
                if pol == "FP64":
                    continue
                w = flat_state(runs[pol][k])
                Z = cast_model(runs[pol][k], c["V"], "FP64")(X)[0].detach()        # iki ağırlık da FP64'te
                Zc = cast_model(ref, c["V"], pol)(X)[0].detach()                   # aynı ağırlık, düşük format
                dist = torch.linalg.norm(w - w64).item()
                moved = torch.linalg.norm(w64 - w0).item()
                r = {"model": tag, "k": k, "policy": pol,
                     "D_w": rel_fro(w, w64),
                     "D_path": dist / moved if moved > 0 else float("nan"),
                     "D_logit": rel_fro(Z, Z64), "E_q": rel_fro(Zc, Z64),
                     "nan_weights": (~torch.isfinite(w)).double().mean().item()}
                rows.append(r)
                print(f"        {k:>4} {pol:9}{r['D_w']:>10.2e}{r['D_path']:>10.2e}{r['D_logit']:>10.2e}"
                      f"{r['E_q']:>10.2e}{r['D_logit'] / r['E_q']:>9.1f}{r['nan_weights']:>12.0%}")
    save_csv("a6_5_divergence", rows)

    # LayerNorm γ (başlangıç 1): BF16'da η = 1e-3'lük güncelleme kaybolur mu?
    for pol in ("FP64", "BF16", "MIX-BF16"):
        sn = torch.load(A6_DIR / f"E0_{pol}.pt")["snaps"][100]
        gam = torch.cat([v.flatten() for name, v in sn.items() if name.endswith("gamma")])
        print(f"E0 {pol:9} 100 adımda değişen γ: {(gam != 1).sum().item():>3} / {gam.numel()}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, tag in zip(axes, ("E0", "T0")):
        for pol in (p for p in POLICIES if p != "FP64"):
            sel = [r for r in rows if r["model"] == tag and r["policy"] == pol and r["k"] > 0]
            ks = [r["k"] for r in sel]
            dead = any(r["nan_weights"] > 0 for r in sel)
            line, = ax.semilogy(ks, [r["D_logit"] for r in sel], "o-",
                                label=pol + (" (NaN by step 10)" if dead else ""))
            ax.semilogy(ks, [r["E_q"] for r in sel], "--", color=line.get_color(), alpha=0.5)
        ax.set_title(f"{tag}: independent runs (solid) vs. fixed checkpoint E_q (dashed)")
        ax.set_xlabel("update k")
        ax.set_xticks([10, 50, 100])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("relative logit difference to FP64")
    axes[1].legend(fontsize=8, loc="center")
    plt.tight_layout()
    plt.savefig(FIG / "fig_6_5_divergence.png", dpi=150)
    print("6.5(b) bitti ✓  tablo -> results/a6_5_divergence.csv, grafik -> fig_6_5_divergence.png")


if __name__ == "__main__":
    import sys
    TASKS = {
        "6.1": [run_6_1_formats, run_6_1_one_plus_x],
        "6.2": [run_6_2_cancellation],
        "6.3": [run_6_3_matmul_random, run_6_3_matmul_gpt],
        "6.4": [run_6_4_softmax_examples, run_6_4_softmax_gpt],
        "6.5": [run_6_5_training],
        "6.5a": [run_6_5_inference],
        "6.5b": [run_6_5_divergence],
    }
    chosen = sys.argv[1:] or list(TASKS)          # argüman yoksa hepsi
    for t in chosen:
        for fn in TASKS[t]:
            fn()
