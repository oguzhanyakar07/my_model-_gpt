"""E0 ve T0: Ödev 1–2'nin orijinal modeli (tek baş), iki korpusta. Final proje baseline'ı."""
import math
from corpus import prepare
from trainer import train, save_run, evaluate

if __name__ == "__main__":
    for name, tag, snaps in [("en", "E0", ()), ("tr", "T0", (24500,))]:
        c = prepare(name)
        model, res = train({"corpus": name, "snapshot_steps": snaps}, c)
        out = save_run(tag, model, res, c)
        l_tr = evaluate(model, c["train"], 64)
        l_va = evaluate(model, c["val"], 64)
        print(f"[{tag}] train {l_tr:.4f} | val {l_va:.4f} | G = {l_va - l_tr:+.4f} | "
              f"PPL_val {math.exp(l_va):.3f} | {res['train_time']:.0f} sn  -> {out}\n")
