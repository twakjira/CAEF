import math
import torch
import torch.nn as nn

class Block(nn.Module):

    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        h = self.n1(x)
        x = x + self.att(h, h, h, key_padding_mask=~mask, need_weights=False)[0]
        return x + self.ff(self.n2(x))

class _Pool(nn.Module):

    def __init__(self, d_in, d, drop, n_z=0):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(drop), nn.Linear(d_in, d), nn.GELU())
        self.zf = nn.Sequential(nn.Linear(n_z, d), nn.GELU(), nn.Linear(d, d)) if n_z else None
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 6))
        self.aux = {}

    def head(self, bag, Z):
        if self.zf is not None and Z is not None:
            bag = bag + self.zf(Z)
        return self.out(bag).view(-1, 2, 3).sort(-1, descending=True).values

class MeanPool(_Pool):

    def __init__(self, d_in, d=256, drop=0.1, n_z=0, **_):
        super().__init__(d_in, d, drop, n_z)
        self.g = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop))

    def forward(self, X, M, Z=None):
        h = self.f(X)
        m = M.unsqueeze(-1).float()
        return self.head(self.g((h * m).sum(1) / m.sum(1).clamp_min(1)), Z)

class MaxPool(_Pool):

    def __init__(self, d_in, d=256, drop=0.1, n_z=0, **_):
        super().__init__(d_in, d, drop, n_z)
        self.g = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop))

    def forward(self, X, M, Z=None):
        h = self.f(X).masked_fill(~M.unsqueeze(-1), -10000.0)
        return self.head(self.g(h.max(1).values), Z)

class GatedABMIL(_Pool):

    def __init__(self, d_in, d=256, drop=0.1, n_z=0, **_):
        super().__init__(d_in, d, drop, n_z)
        (self.V, self.U, self.w) = (nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1))

    def forward(self, X, M, Z=None):
        h = self.f(X)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1).masked_fill(~M, -10000.0).softmax(-1)
        return self.head(torch.einsum('bn,bnd->bd', a, h), Z)

class CLAMSB(_Pool):

    def __init__(self, d_in, d=256, drop=0.1, n_z=0, **_):
        super().__init__(d_in, d, drop, n_z)
        (self.V, self.U, self.w) = (nn.Linear(d, 128), nn.Linear(d, 128), nn.Linear(128, 1))
        self.inst = nn.Linear(d, 2)

    def forward(self, X, M, Z=None):
        h = self.f(X)
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1).masked_fill(~M, -10000.0).softmax(-1)
        self.aux = dict(attn=a, inst_logits=self.inst(h), mask=M)
        return self.head(torch.einsum('bn,bnd->bd', a, h), Z)

class DSMIL(_Pool):

    def __init__(self, d_in, d=256, drop=0.1, n_z=0, **_):
        super().__init__(d_in, d, drop, n_z)
        self.inst = nn.Linear(d, 1)
        self.q = nn.Linear(d, 128)
        self.vv = nn.Sequential(nn.Dropout(drop), nn.Linear(d, d))
        self.mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())

    def forward(self, X, M, Z=None):
        h = self.f(X)
        s = self.inst(h).squeeze(-1).masked_fill(~M, -10000.0)
        crit = h[torch.arange(h.shape[0]), s.argmax(1)]
        (qh, qc) = (self.q(h), self.q(crit).unsqueeze(1))
        a = ((qh * qc).sum(-1) / math.sqrt(qh.shape[-1])).masked_fill(~M, -10000.0).softmax(-1)
        bag = torch.einsum('bn,bnd->bd', a, self.vv(h))
        self.aux = dict(max_inst_logit=s.max(1).values)
        return self.head(self.mix(torch.cat([bag, crit], -1)), Z)

class TransMIL(_Pool):

    def __init__(self, d_in, d=256, heads=4, layers=2, drop=0.1, n_z=0, **_):
        super().__init__(d_in, d, drop, n_z)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, X, M, Z=None):
        h = torch.cat([self.cls_tok.expand(X.shape[0], -1, -1), self.f(X)], 1)
        m = torch.cat([torch.ones_like(M[:, :1]), M], 1)
        for b in self.blocks:
            h = b(h, m)
        return self.head(self.norm(h[:, 0]), Z)
REGISTRY = {'meanpool': MeanPool, 'maxpool': MaxPool, 'abmil': GatedABMIL, 'clam': CLAMSB, 'dsmil': DSMIL, 'transmil': TransMIL}

def aux_loss(net, Y, k=8):
    a = net.aux
    y = Y[:, 0]
    ok = torch.isfinite(y)
    if not a or not ok.any():
        return 0.0
    lab = (y[ok] >= 2).float()
    L = 0.0
    if 'inst_logits' in a:
        att = a['attn'][ok].float()
        il = a['inst_logits'][ok].float()
        m = a['mask'][ok]
        kk = max(1, min(k, int(m.sum(1).min().item())))
        top = att.masked_fill(~m, -1.0).topk(kk, 1).indices
        bot = att.masked_fill(~m, 2.0).topk(kk, 1, largest=False).indices
        lt = torch.gather(il, 1, top.unsqueeze(-1).expand(-1, -1, 2))
        lb = torch.gather(il, 1, bot.unsqueeze(-1).expand(-1, -1, 2))
        tgt_top = lab.long().unsqueeze(1).expand(-1, kk)
        ce = nn.functional.cross_entropy(lt.reshape(-1, 2), tgt_top.reshape(-1))
        pos = lab > 0
        if pos.any():
            ce = ce + nn.functional.cross_entropy(lb[pos].reshape(-1, 2), torch.zeros_like(tgt_top)[pos].reshape(-1))
        L = L + 0.3 / 0.7 * ce
    if 'max_inst_logit' in a:
        L = L + 0.5 * nn.functional.binary_cross_entropy_with_logits(a['max_inst_logit'][ok].float(), lab)
    return L
