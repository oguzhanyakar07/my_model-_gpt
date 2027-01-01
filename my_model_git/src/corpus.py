"""İki korpus için veri hazırlığı: okuma, ön işleme, bölme, vocabulary, batch.
"""
from pathlib import Path
import hashlib
import unicodedata
import torch


ROOT = Path(__file__).parent

# ---------- Korpus tanımları ----------
# start_marker: metnin gerçekten başladığı yer. Bundan önceki kısım atılır.
CORPORA = {
    "en": {"file": "tiny_shakespeare.txt", "start_marker": None},
    "tr": {"file": "NutukE451.txt", "start_marker": "Samsun\u2019a Çıktığım Gün"},
}


def load_text(name):
    """Korpusu okur, ön işlemeyi uygular.  ->  (metin, bilgi sözlüğü)"""
    cfg = CORPORA[name]
    path = ROOT.parent / "data" / cfg["file"]
    raw = path.read_bytes()                       # ham baytlar
    text = raw.decode("utf-8")                    # bozuk bayt varsa hata verir
    assert unicodedata.is_normalized("NFC", text), "metin NFC değil"

    n_raw = len(text)
    marker = cfg["start_marker"]
    if marker is not None:
        assert text.count(marker) == 1, "başlangıç işareti tam bir kez geçmeli"
        text = text[text.index(marker):]          # işaretten önceki kısmı at

    info = {
        "file": cfg["file"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "chars_raw": n_raw,
        "chars_removed": n_raw - len(text),
        "chars": len(text),
    }
    return text, info


# ---------- Bölme ----------
SPLIT = (90, 5, 5)      # yüzde: train / val / test


def split_text(text, split=SPLIT):
    """Metni sıralı, örtüşmeyen üç parçaya böler (tokenizasyondan ÖNCE)."""
    assert sum(split) == 100
    N = len(text)
    n_tr = N * split[0] // 100                    # floor(0.90 N)
    n_trva = N * (split[0] + split[1]) // 100     # floor(0.95 N)
    return text[:n_tr], text[n_tr:n_trva], text[n_trva:]


# ---------- Vocabulary ----------
def build_vocab(train_text):
    """Vocabulary YALNIZCA train parçasından kurulur."""
    chars = sorted(set(train_text))                  # Unicode kod noktasına göre sıralı
    stoi = {c: i for i, c in enumerate(chars)}      # karakter -> indeks  (f)
    return chars, stoi                               # chars[i]: indeks -> karakter (f^-1)


def encode(s, stoi):
    """Metin -> indeks tensörü. Vocabulary'de olmayan karakter varsa durur."""
    unknown = sorted(set(s) - stoi.keys())
    if unknown:
        raise ValueError(f"vocabulary'de olmayan karakterler: {unknown}")
    return torch.tensor([stoi[c] for c in s], dtype=torch.long)


def decode(ids, chars):
    """İndeksler -> metin."""
    return "".join(chars[int(i)] for i in ids)


# ---------- Batch ----------
def get_batch(data, B, T, gen):
    """data: (M,) kodlanmış parça.  ->  X, Y: (B, T).
    gen: batch'lere özel rastgele sayı üreteci (başlatmadan bağımsız)."""
    M = len(data)
    assert M > T, "parça bu T için çok kısa"
    r = torch.randint(0, M - T, (B,), generator=gen)     # r ∈ {0, ..., M-T-1}
    idx = r[:, None] + torch.arange(T)                     # (B, T): r_b + t
    return data[idx], data[idx + 1]                        # X, Y: Y bir sağa kaydırılmış


# ---------- Hepsi bir arada ----------
def prepare(name):
    """Korpusu oku, böl, vocabulary kur, üç parçayı kodla."""
    text, info = load_text(name)
    tr, va, te = split_text(text)
    chars, stoi = build_vocab(tr)
    return {
        "name": name, "info": info, "chars": chars, "stoi": stoi, "V": len(chars),
        "train": encode(tr, stoi), "val": encode(va, stoi), "test": encode(te, stoi),
    }
