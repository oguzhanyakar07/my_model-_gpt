"""Ödev 7: korpuslar ve embedding geometrisi, mimari/parametre sayımı, optimizasyon."""
import copy
import csv
import math
import re
import time
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from ckpt_utils import load_model
from engine import BASE, data, run_many
from model import GPT, cross_entropy
from optim import Adam
from corpus import decode, encode, get_batch, load_text, prepare, split_text

ROOT = Path(__file__).parent
FIG, RES = ROOT / "figures", ROOT / "results"
TAGS = (("E0", "en"), ("T0", "tr"))
VOWELS = {"en": "aeiou", "tr": "aeıioöuü"}


def save_csv(name, rows):
    RES.mkdir(exist_ok=True)
    with open(RES / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------- 7.1 (a): korpus istatistikleri ----------
def words_of(text):
    """Harf dizileri; kesme işaretinden sonraki ek aynı kelimede kalır (Samsun’a = 1 kelime)."""
    return re.findall(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*", text)


def lower(s, name):
    """Küçük harf; Türkçede I->ı, İ->i."""
    return (s.replace("I", "ı").replace("İ", "i") if name == "tr" else s).lower()


def run_7_1_corpus():
    rows, freqs, growth = [], {}, {}
    for tag, name in TAGS:
        text, info = load_text(name)
        parts = split_text(text)
        c = prepare(name)
        for p, key in zip(parts, ("train", "val", "test")):
            assert len(p) == len(c[key])                          # karakter tokenizasyonu: token = karakter
        cnt = Counter(parts[0])                                   # yalnız train
        N = len(parts[0])
        H = -sum(n / N * math.log(n / N) for n in cnt.values())   # unigram entropisi (nat)
        freqs[tag] = cnt.most_common()
        W = [lower(w, name) for w in words_of(parts[0])]
        seen, curve = set(), []
        for i, w in enumerate(W, 1):
            seen.add(w)
            if i % 5000 == 0:
                curve.append((i, len(seen)))
        growth[tag] = curve
        rows.append({"corpus": name, "V": c["V"], "train": len(parts[0]), "val": len(parts[1]),
                     "test": len(parts[2]), "log_V": math.log(c["V"]), "H_unigram": H,
                     "chars_for_99pct": next(k for k in range(1, c["V"] + 1)
                                             if sum(n for _, n in freqs[tag][:k]) >= 0.99 * N),
                     "words": len(W), "word_types": len(seen),
                     "mean_word_len": sum(map(len, W)) / len(W),
                     "types_at_100k": dict(curve).get(100_000), "removed_chars": info["chars_removed"]})
        fam = Counter(w for w in W if w.startswith("millet" if name == "tr" else "nation"))
        print(f"[{name}] kök {'millet' if name == 'tr' else 'nation'!r}: {len(fam)} farklı biçim, "
              f"örnek: {[w for w, _ in fam.most_common(10)]}")
    for k in rows[0]:
        print(f"  {k:16}" + "".join(f"{r[k]:>14.4f}" if isinstance(r[k], float) else f"{r[k]!s:>14}" for r in rows))
    save_csv("a7_1_corpus", rows)

    d, dV = 64, rows[1]["V"] - rows[0]["V"]
    n_par = {t: sum(p.numel() for p in load_model(f"runs/{t}/final.pt")[0].parameters()) for t, _ in TAGS}
    print(f"ΔN = 2d(V_TR - V_EN) = 2·{d}·{dV} = {2 * d * dV},  ölçülen {n_par['T0'] - n_par['E0']}  {n_par}")
    assert n_par["T0"] - n_par["E0"] == 2 * d * dV

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax, (tag, name) in zip(axes, TAGS):
        top = freqs[tag][:40]
        tot = sum(n for _, n in freqs[tag])
        ax.bar(range(len(top)), [n / tot for _, n in top], color="C0" if tag == "E0" else "C1")
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels([{" ": "␣", "\n": "↵"}.get(ch, ch) for ch, _ in top], fontsize=8,
                           fontfamily="DejaVu Sans")
        ax.set_title(f"{tag}: 40 most frequent tokens (train)")
        ax.set_ylabel("relative frequency")
    for tag, _ in TAGS:
        axes[2].plot(*zip(*growth[tag]), label=tag)
    axes[2].set_title("word-type growth (train)")
    axes[2].set_xlabel("words read")
    axes[2].set_ylabel("distinct word forms")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "fig_7_1_corpus.png", dpi=150)


# ---------- 7.1 (b): embedding geometrisi ----------
def cosine(W):
    """C_ij = w_i·w_j / (|w_i||w_j|)"""
    U = W / W.norm(dim=1, keepdim=True)
    return U @ U.T


def spectrum(W):
    """Tekil değerler, katılım oranı (Σσ²)²/Σσ⁴ ve enerjinin %90'ı için gereken boyut."""
    s = torch.linalg.svdvals(W)
    e = s ** 2
    return s, (e.sum() ** 2 / (e ** 2).sum()).item(), int((e.cumsum(0) / e.sum() < 0.9).sum()) + 1


def run_7_1_geometry():
    rows, spec = [], {}
    fig, axes = plt.subplots(1, 3, figsize=(19, 6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for ax, (tag, name) in zip(axes, TAGS):
        c = prepare(name)
        model = load_model(f"runs/{tag}/final.pt")[0]
        W0 = torch.load(f"runs/a6/{tag}_init_fp64.pt")["W_E"].double()
        W1 = model.W_E.detach().double()

        X = c["val"][:64]                                         # O·W_E = satır seçme; H0 = O·W_E + W_P
        O = F.one_hot(X, c["V"]).double()
        assert torch.equal(O @ W1, W1[X])
        assert torch.allclose((O @ W1 + model.W_P.double()).float(), model.embed(X[None])[0], atol=1e-6)

        vow = list(VOWELS[name])                                  # önce ünlüler, sonra train'de >= 200 geçen ünsüzler
        n_train = Counter(c["train"].tolist())
        con = [ch for ch in c["chars"] if ch.isalpha() and ch.islower() and ch not in vow
               and ch not in "âîû" and n_train[c["stoi"][ch]] >= 200]
        ids = [c["stoi"][ch] for ch in vow + con]
        nv = len(vow)
        off = ~torch.eye(len(ids), dtype=torch.bool)
        for when, W in (("init", W0), ("trained", W1)):
            C = cosine(W[ids])
            s, pr, r90 = spectrum(W)
            spec[(tag, when)] = s
            up = (lambda ch: {"i": "İ", "ı": "I"}.get(ch, ch.upper())) if name == "tr" else str.upper
            pairs = [(c["stoi"][ch], c["stoi"][up(ch)]) for ch in vow + con if up(ch) in c["stoi"]]
            CW = cosine(W)
            rows.append({"model": tag, "when": when,
                         "cos_vowel_vowel": C[:nv, :nv][off[:nv, :nv]].mean().item(),
                         "cos_cons_cons": C[nv:, nv:][off[nv:, nv:]].mean().item(),
                         "cos_vowel_cons": C[:nv, nv:].mean().item(),
                         "cos_case_pairs": sum(CW[i, j].item() for i, j in pairs) / len(pairs),
                         "participation": pr, "dim90": r90, "sigma1": s[0].item(), "fro": W.norm().item()})
        C = cosine(W1[ids])
        print(f"[{tag}] en yakın komşular (kosinüs): " + "  ".join(
            f"{ch}→{(vow + con)[int((C[i] - 2 * torch.eye(len(ids))[i]).argmax())]}" for i, ch in enumerate(vow + con)))
        im = ax.imshow(C.numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.axhline(nv - 0.5, color="k", lw=1)
        ax.axvline(nv - 0.5, color="k", lw=1)
        ax.set_xticks(range(len(ids)), vow + con)
        ax.set_yticks(range(len(ids)), vow + con)
        ax.set_title(f"{tag}: cosine similarity of $W_E$ (vowels first)")
        fig.colorbar(im, ax=ax, fraction=0.046)
    for (tag, when), s in spec.items():
        axes[2].plot(range(1, len(s) + 1), s, "-" if when == "trained" else "--",
                     color="C0" if tag == "E0" else "C1", label=f"{tag} {when}")
    axes[2].set_title("singular values of $W_E$")
    axes[2].set_xlabel("index")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "fig_7_1_geometry.png", dpi=150)
    for k in rows[0]:
        print(f"  {k:16}" + "".join(f"{r[k]:>12.3f}" if isinstance(r[k], float) else f"{r[k]!s:>12}" for r in rows))
    save_csv("a7_1_geometry", rows)


# ---------- 7.1 (c): örnek üretimler ----------
def run_7_1_samples():
    RES.mkdir(exist_ok=True)
    with open(RES / "a7_1_samples.txt", "w", encoding="utf-8") as f:
        for (tag, name), prompt in zip(TAGS, ("To be, or not to be", "Samsun\u2019a çıktım")):
            c = prepare(name)
            model = load_model(f"runs/{tag}/final.pt")[0]
            torch.manual_seed(451)
            out = decode(model.generate(encode(prompt, c["stoi"])[None], 300)[0], c["chars"])
            f.write(f"=== {tag}, prompt {prompt!r}, tau = 1.0, seed 451 ===\n{out}\n\n")
            print(f"=== {tag} ===\n{out}\n")


 # ---------- 7.2: parametre sayımı, maliyet, attention ----------
def count_params(V, T=64, d=64, L=2, d_ff=None, tied=False):
    """Kesin parametre sayısı (baş sayısı h sonucu değiştirmez: h·d_k = d)."""
    d_ff = d_ff or 4 * d
    block = 4 * d * d + 2 * d * d_ff + (d_ff + d) + 4 * d         # Q,K,V,O + W1,W2 + b1,b2 + iki LN (γ, β)
    return (1 if tied else 2) * V * d + T * d + L * block + 2 * d  # + son LN


def macs(V, T, d, L, d_ff):
    """Bir dizinin ileri geçişindeki çarpma-toplama sayısı, bileşenlere ayrılmış."""
    return {"QKV+O projections": L * 4 * T * d * d, "attention scores + AV": L * 2 * T * T * d,
            "FFN": L * 2 * T * d * d_ff, "vocabulary projection": T * d * V}


def run_7_2_params():
    rows = []
    cases = [("E0", 65, {}), ("T0", 96, {}), ("h=4", 65, {"n_head": 4}), ("d=128", 65, {"d": 128}),
             ("L=4", 65, {"L": 4}), ("T=128", 65, {"T": 128})]
    print(f"{'model':8}{'kesin':>9}{'ölçülen':>9}{'Vd+Td+12Ld²':>13}{'tied kesin':>12}{'yaklaşım hatası':>17}")
    for label, V, kw in cases:
        k = {"T": 64, "d": 64, "L": 2, **{a: b for a, b in kw.items() if a != "n_head"}}
        exact = count_params(V, **k)
        real = sum(p.numel() for p in GPT(V, **kw).parameters())
        assert exact == real
        approx = V * k["d"] + k["T"] * k["d"] + 12 * k["L"] * k["d"] ** 2
        tied = count_params(V, **k, tied=True)
        rows.append({"model": label, "V": V, "exact": exact, "tied": tied, "approx_tied": approx,
                     "rel_err_vs_tied": (approx - tied) / tied, **macs(V, k["T"], k["d"], k["L"], 4 * k["d"])})
        print(f"{label:8}{exact:>9}{real:>9}{approx:>13}{tied:>12}{(approx - tied) / tied:>17.2%}")
    save_csv("a7_2_params", rows)

    Ts = [32, 64, 128, 256, 512, 1024]                            # süre - T: öngörü 2LT²d + (doğrusal terimler)
    ms, tot, share = [], [], []
    for T in Ts:
        torch.manual_seed(451)
        m, X = GPT(65, T=T), torch.randint(0, 65, (4, T))
        ts = []
        with torch.no_grad():
            for i in range(25):
                t0 = time.perf_counter()
                m(X)
                ts.append(time.perf_counter() - t0)
        c = macs(65, T, 64, 2, 256)
        ms.append(1000 * sorted(ts[5:])[10])
        tot.append(sum(c.values()))
        share.append(c["attention scores + AV"] / tot[-1])
        print(f"T={T:5d}  {ms[-1]:8.2f} ms   MAC/dizi {tot[-1]:.2e}   T² teriminin payı {share[-1]:.0%}")
    save_csv("a7_2_context_cost", [{"T": a, "ms_B4": b, "macs": c, "quadratic_share": s}
                                   for a, b, c, s in zip(Ts, ms, tot, share)])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for i, (tag, V) in enumerate((("E0", 65), ("T0", 96))):
        bottom = 0
        parts = {"$W_E$": V * 64, "$W_P$": 64 * 64, "attention": 2 * 4 * 64 ** 2, "FFN": 2 * (8 * 64 ** 2 + 5 * 64),
                 "LayerNorm": 5 * 2 * 64, "$W_{voc}$": V * 64}
        assert sum(parts.values()) == count_params(V)
        for j, (p, n) in enumerate(parts.items()):
            axes[0].bar(i, n, bottom=bottom, color=f"C{j}", label=p if i == 0 else None)
            bottom += n
    axes[0].set_xticks([0, 1], ["E0", "T0"])
    axes[0].set_xlim(-0.6, 2.4)
    axes[0].set_ylabel("trainable parameters")
    axes[0].legend(loc="right", fontsize=8)
    axes[1].loglog(Ts, ms, "o-", label="measured forward time (B=4)")
    axes[1].loglog(Ts, [t * ms[-1] / tot[-1] for t in tot], "--", label="MAC model (scaled to T=1024)")
    axes[1].set_xlabel("context length T")
    axes[1].set_ylabel("ms")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(FIG / "fig_7_2_params_cost.png", dpi=150)


@torch.no_grad()
def attention_maps(model, X):
    """Her bloğun attention ağırlıkları: (B, h, T, T) listesi."""
    H, maps = model.embed(X), []
    for b in model.blocks:
        out, A = b.attn(b.ln1(H), return_attn=True)
        maps.append(A if A.dim() == 4 else A[:, None])
        H = H + out
        H = H + b.ffn(b.ln2(H))
    return maps


def run_7_2_attention():
    T, rows = 64, []
    i = torch.arange(T)
    dist = (i[:, None] - i[None, :]).float()
    uni = torch.tril(torch.ones(T, T)) / (i[:, None] + 1)          # kıyas: geçmişe eşit dağılmış attention
    fig, axes = plt.subplots(2, 2, figsize=(13, 13))

    def stats(A):                                                   # A: (B, T, T)
        ent = -(A * torch.where(A > 0, A, 1.0).log()).sum(-1)
        return {"self": A.diagonal(dim1=-2, dim2=-1).mean().item(),
                "previous": A.diagonal(-1, -2, -1).mean().item(),
                "mean_distance": (A * dist).sum(-1).mean().item(), "entropy": ent.mean().item()}

    for r, (tag, name) in enumerate(TAGS):
        c = prepare(name)
        model = load_model(f"runs/{tag}/final.pt")[0]
        X = c["val"][:128 * T].view(128, T)                        # istatistik: 128 val penceresi
        maps = attention_maps(model, X)
        for l, A in enumerate(maps):
            assert torch.allclose(A.sum(-1), torch.ones(()), atol=1e-5) and (A.triu(1) == 0).all()
            rows.append({"model": tag, "block": l + 1, **stats(A[:, 0])})
            n = 40                                                  # okunabilirlik: ilk 40 konum
            lab = [{" ": "␣", "\n": "↵"}.get(ch, ch) for ch in decode(X[0, :n], c["chars"])]
            ax = axes[r][l]
            im = ax.imshow(A[0, 0, :n, :n].numpy(), cmap="viridis", vmin=0)
            ax.set_xticks(range(n), lab, fontsize=7, fontfamily="DejaVu Sans")
            ax.set_yticks(range(n), lab, fontsize=7, fontfamily="DejaVu Sans")
            ax.set_title(f"{tag}, block {l + 1}: attention weights")
            ax.set_xlabel("attended position j (key)")
            ax.set_ylabel("position i (query)")
            fig.colorbar(im, ax=ax, fraction=0.046)
    rows.append({"model": "uniform", "block": "-", **stats(uni[None])})
    for w in rows:
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in w.items()))
    save_csv("a7_2_attention", rows)
    plt.tight_layout()
    plt.savefig(FIG / "fig_7_2_attention.png", dpi=150)


# ---------- 7.3 (a): merkezi farkla gradyan kontrolü ----------
def run_7_3_gradcheck():
    hs = [10.0 ** -k for k in range(1, 11)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    rows = []
    for ax, (tag, name) in zip(axes, TAGS):
        c = prepare(name)
        X, Y = get_batch(c["train"], 4, 64, torch.Generator().manual_seed(451))
        m64 = load_model(f"runs/{tag}/final.pt")[0].double()

        def loss_of(m):
            with torch.no_grad():
                return m(X, Y)[1].item()

        # (i) Koordinat koordinat: her parametre tensöründe |g|'si en büyük eleman, h = 1e-5
        m64.zero_grad()
        m64(X, Y)[1].backward()
        worst = 0.0
        for pname, p in m64.named_parameters():
            k = int(p.grad.abs().argmax())
            g, w = p.grad.flatten()[k].item(), p.data.view(-1)
            old = w[k].item()
            w[k] = old + 1e-5
            up = loss_of(m64)
            w[k] = old - 1e-5
            dn = loss_of(m64)
            w[k] = old
            fd = (up - dn) / 2e-5
            err = abs(fd - g) / abs(g)
            worst = max(worst, err)
            rows.append({"model": tag, "parameter": pname, "analytic": g, "central_diff": fd, "rel_err": err})
        n_t = len(list(m64.parameters()))
        print(f"[{tag}] {n_t} tensörün her birinde bir eleman: en büyük göreli hata {worst:.1e}")
        assert worst < 1e-5

        # (ii) Rastgele birim yön v boyunca, h taraması: FP64 ve FP32
        for dt, style in ((torch.float64, "o-"), (torch.float32, "s--")):
            m = copy.deepcopy(m64).to(dt)
            ps = list(m.parameters())
            m.zero_grad()
            m(X, Y)[1].backward()
            gen = torch.Generator().manual_seed(451)
            v = [torch.randn(p.shape, generator=gen, dtype=torch.float64) for p in ps]
            nv = math.sqrt(sum((a ** 2).sum().item() for a in v))
            v = [(a / nv).to(dt) for a in v]
            exact = sum((p.grad.double() * a.double()).sum().item() for p, a in zip(ps, v))
            theta = [p.data.clone() for p in ps]
            errs = []
            for h in hs:
                side = []
                for s in (+1, -1):
                    for p, t, a in zip(ps, theta, v):
                        p.data = t + s * h * a
                    side.append(loss_of(m))
                errs.append(abs((side[0] - side[1]) / (2 * h) - exact) / abs(exact))
            for p, t in zip(ps, theta):
                p.data = t
            nm = "FP64" if dt == torch.float64 else "FP32"
            print(f"      yön türevi {exact:+.4e}, {nm}: " + " ".join(f"{e:.0e}" for e in errs))
            ax.loglog(hs, [max(e, 1e-13) for e in errs], style, label=nm)
            if nm == "FP64":
                ax.loglog(hs, [errs[1] * (h / hs[1]) ** 2 for h in hs], ":", color="gray", label=r"$O(h^2)$")
        ax.set_ylim(1e-12, 1e4)
        ax.set_title(f"{tag}: directional gradient check")
        ax.set_xlabel("finite-difference step $h_{fd}$")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("relative error")
    save_csv("a7_3_gradcheck", rows)
    plt.tight_layout()
    plt.savefig(FIG / "fig_7_3_gradcheck.png", dpi=150)


# ---------- 7.3 (b): GD, SGD, Momentum, Adam (aynı veri bütçesi) ----------
OPT_GRID = {"gd": (0.3, 1.0, 3.0), "sgd": (0.1, 0.3, 1.0), "momentum": (0.03, 0.1, 0.3), "adam": (3e-4, 1e-3, 3e-3)}
OPT_LABEL = {"gd": "GD (full batch)", "sgd": "SGD", "momentum": "Momentum", "adam": "Adam"}


def run_7_3_optimizers():
    per_epoch = {n: (len(data(n)["train"]) - 1) // 64 // 32 for _, n in TAGS}       # bir GD adımı = bu kadar batch
    cfgs = []
    for _, name in TAGS:
        for o, lrs in OPT_GRID.items():
            extra = {"steps": 3, "eval_every": 1} if o == "gd" else {}
            cfgs += [{"corpus": name, "opt": o, "lr": lr, **extra} for lr in lrs]
    res = run_many(cfgs)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for j, (tag, name) in enumerate(TAGS):
        for i, (o, lrs) in enumerate(OPT_GRID.items()):
            rs = [r for r in res if r["cfg"]["corpus"] == name and r["cfg"]["opt"] == o]
            for r in rs:
                # Eski önbellekte normlar 1, 1+stride, ... adımlarında tutuldu.
                steps = r["cfg"].get("steps", BASE["steps"])
                grad_step = r.get("grad_step", 1 + (len(r["gnorm"]) - 1) * max(1, steps // 100))
                rows.append({"model": tag, "optimizer": o, "lr": r["cfg"]["lr"], "val": r["val"], "train": r["train"],
                             "gap": r["gap"], "grad_step": grad_step, "grad_norm": r["gnorm"][-1], "time_s": r["time"], "mem_MB": r["mem_MB"]})
            best = min(rs, key=lambda r: r["val"] if math.isfinite(r["val"]) else 9e9)
            f = per_epoch[name] if o == "gd" else 1
            axes[0][j].plot([s * f for s, _ in best["curve"]], [v for _, v in best["curve"]], "o-", ms=3, color=f"C{i}",
                            label=f"{OPT_LABEL[o]}, η={best['cfg']['lr']:g}")
            axes[1][j].semilogx([r["cfg"]["lr"] for r in rs], [r["val"] for r in rs], "o-", color=f"C{i}", label=OPT_LABEL[o])
            axes[1][j].plot(best["cfg"]["lr"], best["val"], "*", ms=15, color=f"C{i}")
        axes[0][j].set_title(f"{tag}: validation loss, best η per method")
        axes[0][j].set_xlabel("batches processed (B=32, T=64)")
        axes[1][j].set_title(f"{tag}: final validation loss vs. η (★ selected)")
        axes[1][j].set_xlabel("learning rate η")
        for ax in axes[:, j]:
            ax.set_ylabel("cross-entropy (nats)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    print(f"{'':4}{'yöntem':10}{'η':>8}{'val':>8}{'G':>8}{'adım':>6}{'|g|':>9}{'süre':>7}{'MB':>6}")
    for r in rows:
        print(f"{r['model']:4}{r['optimizer']:10}{r['lr']:>8g}{r['val']:>8.4f}{r['gap']:>+8.3f}{r['grad_step']:>6}{r['grad_norm']:>9.3f}"
              f"{r['time_s']:>7.0f}{r['mem_MB']:>6.2f}")
    save_csv("a7_3_optimizers", rows)
    plt.tight_layout()
    plt.savefig(FIG / "fig_7_3_optimizers.png", dpi=150)


# ---------- 7.3 (c): Newton ve BFGS, küçük konveks alt problemde ----------
def run_7_3_second_order(iters=100):
    """Yalnız son LayerNorm'un φ = (γ, β) ∈ R^128 parametreleri; gerisi donuk.
    logit = (Ĥ⊙γ + β) W_voc, φ'de lineer -> cross-entropy φ'de konveks."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    rows = []
    for ax, (tag, name) in zip(axes, TAGS):
        m = load_model(f"runs/{tag}/final.pt")[0].double()
        X, Y = get_batch(data(name)["train"], 16, 64, torch.Generator().manual_seed(451))
        with torch.no_grad():
            H = m.embed(X)
            for b in m.blocks:
                H = b(H)
            C = H - H.mean(-1, keepdim=True)
            Hn = (C / torch.sqrt((C * C).mean(-1, keepdim=True) + m.ln_f.eps)).reshape(-1, 64)
            W, y = m.W_voc.detach(), Y.reshape(-1)

        def f(phi):
            return cross_entropy((Hn * phi[:64] + phi[64:]) @ W, y)

        grad, hess = torch.func.grad(f), torch.func.hessian(f)
        phi0 = torch.cat([torch.ones(64), torch.zeros(64)]).double()
        eig = torch.linalg.eigvalsh(hess(phi0))
        assert eig[0] > -1e-10                                     # konvekslik: H ⪰ 0
        L = eig[-1].item()

        def armijo(phi, g, d):                                     # yeterli azalma sağlanana dek adımı yarıla
            t, f0, s = 1.0, f(phi), g @ d
            while f(phi + t * d) > f0 + 1e-4 * t * s and t > 1e-10:
                t /= 2
            return t

        def solve(method):
            phi, v, B = phi0.clone(), torch.zeros(128).double(), torch.eye(128).double() / L
            adam = Adam([phi], lr=0.03)
            fs, t0 = [f(phi).item()], time.perf_counter()
            for _ in range(iters):
                g = grad(phi)
                if g.norm() < 1e-9:                                # yakınsadı
                    break
                if method == "GD":
                    phi = phi - g / L
                elif method == "Momentum":
                    v = 0.9 * v + g
                    phi = phi - v / L
                elif method == "Adam":
                    phi.grad = g
                    adam.step()
                elif method == "Newton":
                    d = -torch.linalg.solve(hess(phi) + 1e-10 * torch.eye(128).double(), g)
                    phi = phi + armijo(phi, g, d) * d
                else:                                              # BFGS: B ≈ H^{-1}, yalnız gradyanlardan
                    d = -B @ g
                    s = armijo(phi, g, d) * d
                    yk = grad(phi + s) - g
                    phi = phi + s
                    if s @ yk > 1e-14:
                        rho = 1 / (s @ yk)
                        E = torch.eye(128).double() - rho * torch.outer(s, yk)
                        B = E @ B @ E.T + rho * torch.outer(s, s)
                fs.append(f(phi).item())
            return fs, 1000 * (time.perf_counter() - t0) / (len(fs) - 1), grad(phi).norm().item()

        out = {k: solve(k) for k in ("GD", "Momentum", "Adam", "BFGS", "Newton")}
        fstar = min(min(fs) for fs, _, _ in out.values())
        print(f"[{tag}] φ boyutu 128, κ(H) = {L / max(eig[0].item(), 1e-300):.1e}, f(φ0) = {out['GD'][0][0]:.4f}, f* = {fstar:.6f}")
        for k, (fs, ms, gn) in out.items():
            hit = next((i for i, v in enumerate(fs) if v - fstar < 1e-3), None)
            print(f"     {k:9} f - f* = {fs[-1] - fstar:.1e}   |g| = {gn:.1e}   1e-3'e iniş: {hit} adım   {ms:.1f} ms/adım")
            rows.append({"model": tag, "method": k, "final_gap": fs[-1] - fstar, "grad_norm": gn,
                         "iters_to_1e-3": hit, "ms_per_iter": ms})
            ax.semilogy([max(v - fstar, 1e-13) for v in fs], label=k)
        ax.set_title(f"{tag}: convex subproblem, final LayerNorm (128 parameters)")
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("$f(\\phi_k) - f^*$")
    axes[0].legend(fontsize=8)
    save_csv("a7_3_second_order", rows)
    plt.tight_layout()
    plt.savefig(FIG / "fig_7_3_second_order.png", dpi=150)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    import sys
    TASKS = {
        "7.1": [run_7_1_corpus, run_7_1_geometry, run_7_1_samples],
        "7.2": [run_7_2_params, run_7_2_attention],
        "7.3a": [run_7_3_gradcheck],
        "7.3b": [run_7_3_optimizers],
        "7.3c": [run_7_3_second_order],
    }
    for t in sys.argv[1:] or list(TASKS):
        for fn in TASKS[t]:
            fn()
