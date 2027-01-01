import hashlib
import torch
from model import GPT


def sha256_of(path):
    """Dosyanın SHA-256 özeti: checkpoint'in kimliği."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(path):
    """Checkpoint'ten modeli ve vocabulary eşlemelerini yükler."""
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["config"]
    model = GPT(cfg["V"], T=cfg["T"], d=cfg["d"], L=cfg["L"], n_head=cfg.get("n_head", 1))
    model.load_state_dict(ckpt["model"])
    model.eval()
    chars = ckpt["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    return model, stoi, itos, cfg
