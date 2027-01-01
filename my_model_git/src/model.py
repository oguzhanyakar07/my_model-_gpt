import torch
import torch.nn as nn
import math



SIGMA = 0.02

def normal_param(*shape):
    """N(0, σ²) ile başlatılmış öğrenilebilir matris."""
    return nn.Parameter(torch.randn(*shape) * SIGMA)

def causal_attention(Q, K, Vm):
    """Q, K, Vm: (..., T, d)  ->  Z: (..., T, d),  A: (..., T, T)"""
    T, d = Q.shape[-2], Q.shape[-1]
    S = Q @ K.transpose(-2, -1) / math.sqrt(d)                    # (..., T, T)
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=Q.device), diagonal=1)
    M = torch.zeros(T, T, dtype=Q.dtype, device=Q.device).masked_fill(future, float("-inf"))   # L10 s.11; -1e9 FP16'ya sığmıyor
    S = S + M                                                     # geleceği maskele
    S = S - S.max(dim=-1, keepdim=True).values                    # stabilite için m_i çıkar
    E = torch.exp(S)
    A = E / E.sum(dim=-1, keepdim=True)                           # satır bazlı softmax
    return A @ Vm, A


def gelu(x):
    """GELU'nun tanh yaklaşımı """
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * x ** 3)))


def cross_entropy(Z, y):
    """Z: (..., V) logitler, y: (...) doğru indeksler  ->  ortalama -log p"""
    lse = torch.logsumexp(Z, dim=-1)                   # LSE_r
    z_y = Z.gather(-1, y.unsqueeze(-1)).squeeze(-1)    # Z_{r, y_r}
    return (lse - z_y).mean()


def sample_categorical(p):
    """p: (B, V) olasılıklar  ->  (B, 1) seçilen indeksler (ters CDF yöntemi)"""
    c = p.cumsum(dim=-1)                                         # birikimli olasılıklar
    u = torch.rand(p.shape[0], 1, device=p.device) * c[:, -1:]  # u ~ U(0, toplam)
    return (c < u).sum(dim=-1, keepdim=True)                     # u'nun ilk aşıldığı indeks                        # (1/BT) Σ (LSE_r - Z_{r,y_r})



class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))    # ölçek, 1 ile başlar
        self.beta = nn.Parameter(torch.zeros(d))    # kaydırma, 0 ile başlar
        self.eps = eps

    def forward(self, H):
        """H: (..., d)  ->  aynı boyut, her satır kendi içinde normalize"""
        mu = H.mean(dim=-1, keepdim=True)              # (..., 1)
        C = H - mu                                     # merkezlenmiş
        v = (C * C).mean(dim=-1, keepdim=True)         # popülasyon varyansı (d'ye bölme)
        H_hat = C / torch.sqrt(v + self.eps)
        return H_hat * self.gamma + self.beta


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_head=1):
        super().__init__()
        assert d % n_head == 0, "d, baş sayısına tam bölünmeli"
        self.n_head = n_head
        self.W_qkv = normal_param(d, 3 * d)   # [W_Q  W_K  W_V] yan yana, bias yok
        self.W_o = normal_param(d, d)         # çıkış projeksiyonu, bias yok

    def forward(self, U, return_attn=False):
        """U: (B, T, d)  ->  F: (B, T, d)"""
        B, T, d = U.shape
        h, d_h = self.n_head, d // self.n_head
        Q, K, Vm = (U @ self.W_qkv).split(d, dim=-1)       # her biri (B, T, d)
        Q = Q.view(B, T, h, d_h).transpose(1, 2)           # (B, h, T, d_h)
        K = K.view(B, T, h, d_h).transpose(1, 2)
        Vm = Vm.view(B, T, h, d_h).transpose(1, 2)
        Z, A = causal_attention(Q, K, Vm)                  # (B, h, T, d_h), (B, h, T, T)
        Z = Z.transpose(1, 2).reshape(B, T, d)             # başları yan yana birleştir
        out = Z @ self.W_o                                 # F = [head_1 ... head_h] W_O
        if h == 1:
            A = A.squeeze(1)                               # tek başta eski (B, T, T) boyutu
        return (out, A) if return_attn else out

class FeedForward(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.W1 = normal_param(d, 4 * d)
        self.b1 = nn.Parameter(torch.zeros(4 * d))
        self.W2 = normal_param(4 * d, d)
        self.b2 = nn.Parameter(torch.zeros(d))

    def forward(self, U):
        h = gelu(U @ self.W1 + self.b1)    # (B, T, 4d)  genişlet + aktivasyon
        return h @ self.W2 + self.b2       # (B, T, d)   geri daralt


class Block(nn.Module):

    def __init__(self, d, n_head=1):
        super().__init__()
        self.ln1 = LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_head)
        self.ln2 = LayerNorm(d)
        self.ffn = FeedForward(d)

    def forward(self, H):
        H = H + self.attn(self.ln1(H))     # Pre-LN: önce normalize, sonra attention, sonra residual
        H = H + self.ffn(self.ln2(H))      # Pre-LN: önce normalize, sonra FFN, sonra residual
        return H


class GPT(nn.Module):
    def __init__(self, V, T=64, d=64, L=2, n_head=1):
        super().__init__()
        self.W_E = normal_param(V, d)                             # token embedding
        self.W_P = normal_param(T, d)                             # pozisyon embedding
        self.blocks = nn.ModuleList([Block(d, n_head) for _ in range(L)])
        self.ln_f = LayerNorm(d)                                  # final LN
        self.W_voc = normal_param(d, V)                           # vocabulary projeksiyonu
                                 # vocabulary projeksiyonu
    def embed(self, X):
        """X: (B, T) indeksler  ->  H0: (B, T, d)"""
        B, T = X.shape
        return self.W_E[X] + self.W_P[:T]

    def forward(self, X, Y=None):
        """X: (B, T)  ->  logits: (B, T, V),  Y verilirse kayıp da döner"""
        assert X.shape[1] <= self.W_P.shape[0], "T, context uzunluğundan büyük olamaz"
        H = self.embed(X)                         # (B, T, d)
        for block in self.blocks:
            H = block(H)                          # (B, T, d)
        logits = self.ln_f(H) @ self.W_voc        # (B, T, V)
        if Y is None:
            return logits, None
        loss = cross_entropy(logits, Y)
        return logits, loss


    @torch.no_grad()

    def generate(self, idx, n_new, temperature=1.0):
        """idx: (B, n) başlangıç indeksleri  ->  (B, n + n_new)"""
        T_max = self.W_P.shape[0]
        for _ in range(n_new):
            ctx = idx[:, -T_max:]                      # 1) en fazla son T token
            logits, _ = self(ctx)                      # 2) pozisyonlar 0'dan başlar (embed içinde)
            z = logits[:, -1, :] / temperature         # 3) sadece son pozisyon, (B, V)
            z = z - z.max(dim=-1, keepdim=True).values
            p = torch.exp(z) / torch.exp(z).sum(dim=-1, keepdim=True)   # stabil softmax
            nxt = sample_categorical(p)                # 4) (B, 1) bir karakter çek
            idx = torch.cat([idx, nxt], dim=1)         #    ve ekle
        return idx
