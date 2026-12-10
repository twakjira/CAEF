import numpy as np
import torch
import torch.nn.functional as F
EPS = 0.0001

def weighted_quantile(e, w, q):
    o = np.argsort(e, 0, kind='stable')
    es = np.take_along_axis(e, o, 0)
    ws = w[o] if w.ndim == 1 else np.take_along_axis(w, o, 0)
    c = (np.cumsum(ws, 0) - 0.5 * ws) / ws.sum(0, keepdims=True)
    out = np.empty(e.shape[1])
    for k in range(e.shape[1]):
        out[k] = np.interp(q, c[:, k], es[:, k])
    return out

def anchored_logits(exceed, weights, q):
    p = np.clip(weighted_quantile(exceed, weights, q), EPS, 1 - EPS)
    return np.log(p / (1 - p))

def relevance(comp, scene, field, mode):
    if mode == 'none':
        return np.ones(len(comp))
    (beam, column, other, wall) = (comp[:, 0], comp[:, 1], comp[:, 2], comp[:, 3])
    if field == 'dmg_rc':
        return 0.25 + beam + column + 0.5 * wall + 0.5 * scene[:, 2]
    return 0.25 + wall + 0.5 * other

def ordinal_loss(z, Y):
    m = torch.isfinite(Y)
    tgt = (Y.nan_to_num(0).unsqueeze(-1) >= torch.arange(1, 4, device=Y.device)).float()
    l = F.binary_cross_entropy_with_logits(z, tgt, reduction='none').sum(-1)
    return (l * m).sum() / m.sum().clamp_min(1)

def grades(z):
    return (z.sort(-1, descending=True).values > 0).sum(-1)
