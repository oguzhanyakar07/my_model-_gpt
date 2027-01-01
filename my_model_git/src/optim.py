import torch


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0                                               # adım sayacı
        self.m = [torch.zeros_like(p) for p in self.params]      # birinci moment, m_0 = 0
        self.v = [torch.zeros_like(p) for p in self.params]      # ikinci moment,  v_0 = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(b1).add_(g, alpha=1 - b1)                 # m_t = β1 m + (1-β1) g
            v.mul_(b2).addcmul_(g, g, value=1 - b2)          # v_t = β2 v + (1-β2) g⊙g
            m_hat = m / (1 - b1 ** self.t)                   # yanlılık düzeltmesi
            v_hat = v / (1 - b2 ** self.t)
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))   # θ_t = θ - η m̂/(√v̂ + ε)
