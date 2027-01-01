"""Final proje: eğitim ve değerlendirme altyapısı."""
import torch
import time
from model import GPT
from optim import Adam
from corpus import prepare, get_batch
import csv
import json
from pathlib import Path


@torch.no_grad()
def evaluate(model, data, T, batch=256, device="cpu"):
    """Örtüşmeyen sabit pencerelerle ortalama cross-entropy (nat/token).
    data: (M,) kodlanmış parça. Deterministik: aynı model + veri -> aynı sayı."""
    was_training = model.training
    model.eval()                                       # dropout vb. kapalı
    starts = torch.arange(0, len(data) - T, T)         # 0, T, 2T, ...
    idx = starts[:, None] + torch.arange(T)            # (pencere sayısı, T)
    total, count = 0.0, 0
    for i in range(0, len(starts), batch):
        j = idx[i:i + batch]
        X, Y = data[j].to(device), data[j + 1].to(device)
        _, loss = model(X, Y)                          # bu grubun ortalama kaybı
        total += loss.item() * Y.numel()               # ortalama -> toplam
        count += Y.numel()
    model.train(was_training)                          # önceki moda geri dön
    return total / count
# ---------- Varsayılan ayarlar = Ödev 1–2'nin orijinal modeli (E0 / T0) ----------
DEFAULTS = dict(
    corpus="en",
    B=32, T=64, d=64, L=2, n_head=1,       # mimari
    lr=1e-3, epochs=50, max_steps=0,       # optimizasyon (max_steps > 0: kısa deneme)
    seed=451,                              # ağırlık başlatma akışı
    batch_seed=None,                       # batch akışı (None -> seed ile aynı sayı)
    eval_every=50, B_val=8,                # eğitim sırasında izleme
    device="cpu",                          # paralel toplama sırasını sabitle (tekrarlanabilirlik)
    deterministic=True,
    snapshot_steps=(),                     # bu adımlarda ağırlıkların kopyası alınır (0 = başlangıç)

)


def train(cfg, c=None, log=print):
    """cfg: DEFAULTS'tan farklı olan ayarlar.  ->  (model, sonuç sözlüğü)"""
    cfg = {**DEFAULTS, **cfg}
    torch.use_deterministic_algorithms(cfg["deterministic"])                         # verilmeyenler varsayılandan
    c = c or prepare(cfg["corpus"])
    B, T, dev = cfg["B"], cfg["T"], cfg["device"]

    # İki ayrı rastgele akış: başlatma ve batch
    torch.manual_seed(cfg["seed"])
    model = GPT(c["V"], T=T, d=cfg["d"], L=cfg["L"], n_head=cfg["n_head"]).to(dev)
    opt = Adam(model.parameters(), lr=cfg["lr"])
    def copy_weights():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    snapshots = {0: copy_weights()} if 0 in cfg["snapshot_steps"] else {}
    bs = cfg["seed"] if cfg["batch_seed"] is None else cfg["batch_seed"]
    g_tr = torch.Generator().manual_seed(bs)          # eğitim batch'leri
    g_monitor = torch.Generator().manual_seed(bs + 2)  # train izleme, eğitimden bağımsız
    g_va = torch.Generator().manual_seed(bs + 1)      # izleme batch'leri (ayrı)

    S_epoch = len(c["train"]) // (B * T)
    S_total = cfg["epochs"] * S_epoch
    if cfg["max_steps"] > 0:
        S_total = min(S_total, cfg["max_steps"])
    log(f"[{c['name']}] V={c['V']}  S_epoch={S_epoch}  S_total={S_total}  cfg={cfg}")

    history = []
    t0 = time.perf_counter()
    for step in range(1, S_total + 1):
        X, Y = get_batch(c["train"], B, T, g_tr)
        _, loss = model(X.to(dev), Y.to(dev))         # güncellemeden ÖNCEKİ kayıp
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in cfg["snapshot_steps"]:
            snapshots[step] = copy_weights()          # bu güncellemeden SONRAKİ ağırlıklar

        if step in (1, S_total) or step % cfg["eval_every"] == 0:
            model.eval()
            with torch.no_grad():
                # İki örneklem de güncelleme sonrası, eşit sayıda token.
                Xt, Yt = get_batch(c["train"], cfg["B_val"], T, g_monitor)
                _, lt = model(Xt.to(dev), Yt.to(dev))
                Xv, Yv = get_batch(c["val"], cfg["B_val"], T, g_va)
                _, lv = model(Xv.to(dev), Yv.to(dev))
            model.train()
            history.append((step, lt.item(), lv.item()))
            if step == 1 or step % 1000 == 0:
                log(f"  adım {step:6d} | train {lt.item():.4f} | val {lv.item():.4f} "
                    f"| {time.perf_counter() - t0:6.1f} sn")

    return model, {"cfg": cfg, "V": c["V"], "S_total": S_total, "history": history,
                   "snapshots": snapshots, "train_time": time.perf_counter() - t0}



# ---------- Kaydetme ----------
RUNS = Path(__file__).parent / "runs"


def save_run(name, model, res, c):
    """runs/<name>/ altına: final.pt, step_<k>.pt, history.csv, config.json"""
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    config = {"V": res["V"], **res["cfg"]}            # ckpt_utils.load_model ile uyumlu
    meta = {"config": config, "chars": c["chars"], "corpus_info": c["info"]}

    torch.save({**meta, "model": model.state_dict(), "step": res["S_total"]}, out / "final.pt")
    for step, w in res["snapshots"].items():
        torch.save({**meta, "model": w, "step": step}, out / f"step_{step}.pt")

    with open(out / "history.csv", "w", newline="") as f:
        csv.writer(f).writerows([("step", "train_loss", "val_loss"), *res["history"]])
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump({**config, "S_total": res["S_total"], "train_time_s": res["train_time"],
                   "corpus_info": c["info"]}, f, indent=2, ensure_ascii=False)
    return out
