import glob
import json
import pathlib
import sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'raw'
FEAT = ROOT / 'data' / 'features'
CAFFE_MEAN_BGR = np.array([103.939, 116.779, 123.68], np.float32)
PUBLISHED_BEST = {'task1': 93.4, 'task2': 88.9, 'task3': 83.0, 'task4': 98.5, 'task5': 78.1, 'task6': 77.0, 'task7': 74.5, 'task8': 72.4}

def find(task, split, kind):
    hits = glob.glob(str(RAW / '**' / f'{task}_{kind}_{split}.npy'), recursive=True)
    return hits[0] if hits else None

def to_rgb01(x):
    x = x + CAFFE_MEAN_BGR
    return np.clip(x[..., ::-1] / 255.0, 0.0, 1.0)

@torch.no_grad()
def encode(X, dino, sig, bs=128):
    mean = torch.tensor(dino.pretrained_cfg['mean']).view(1, 3, 1, 1).cuda()
    std = torch.tensor(dino.pretrained_cfg['std']).view(1, 3, 1, 1).cuda()
    (out_d, out_s) = ([], [])
    for k in range(0, len(X), bs):
        x = torch.from_numpy(to_rgb01(np.asarray(X[k:k + bs]))).permute(0, 3, 1, 2).float().cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tok = dino.forward_features((x - mean) / std)
            (cls, patch) = (tok[:, 0], tok[:, dino.num_prefix_tokens:])
            out_d.append(torch.cat([cls, patch.mean(1)], -1).float().cpu())
            y = F.interpolate(x, size=384, mode='bicubic', align_corners=False).clamp(0, 1)
            e = sig.get_image_features(pixel_values=((y - 0.5) / 0.5).to(torch.bfloat16))
            e = e.pooler_output if hasattr(e, 'pooler_output') else e
            out_s.append(F.normalize(e.float(), dim=-1).cpu())
    return (torch.cat(out_d).numpy().astype(np.float16), torch.cat(out_s).numpy().astype(np.float16))

def main():
    import timm
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from transformers import AutoModel
    FEAT.mkdir(parents=True, exist_ok=True)
    dino = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, num_classes=0, dynamic_img_size=True).cuda().eval()
    sig = AutoModel.from_pretrained('google/siglip-so400m-patch14-384', dtype=torch.bfloat16).cuda().eval()
    tasks = sys.argv[1].split(',') if len(sys.argv) > 1 else [f'task{i}' for i in range(1, 9)]
    res = {}
    for task in tasks:
        paths = {s: (find(task, s, 'X'), find(task, s, 'y')) for s in ('train', 'test')}
        if any((p is None for v in paths.values() for p in v)):
            continue
        feats = {}
        for (s, (px, py)) in paths.items():
            f = FEAT / f'{task}_{s}.npz'
            if not f.exists():
                X = np.load(px, mmap_mode='r')
                (d, g) = encode(X, dino, sig)
                np.savez(f, dino=d, sig=g, y=np.load(py).argmax(1))
            feats[s] = np.load(f)
        Xtr = np.concatenate([feats['train']['dino'], feats['train']['sig']], 1).astype(np.float32)
        Xte = np.concatenate([feats['test']['dino'], feats['test']['sig']], 1).astype(np.float32)
        (mu, sd) = (Xtr.mean(0), Xtr.std(0) + 1e-06)
        (Xtr, Xte) = ((Xtr - mu) / sd, (Xte - mu) / sd)
        (ytr, yte) = (feats['train']['y'], feats['test']['y'])
        (best_c, best) = (None, -1)
        for c in (0.001, 0.003, 0.01, 0.03):
            sc = cross_val_score(LogisticRegression(C=c, max_iter=3000), Xtr, ytr, cv=3).mean()
            if sc > best:
                (best_c, best) = (c, sc)
        clf = LogisticRegression(C=best_c, max_iter=5000).fit(Xtr, ytr)
        acc = 100.0 * float((clf.predict(Xte) == yte).mean())
        res[task] = dict(n_train=int(len(ytr)), n_test=int(len(yte)), linear_probe_acc=round(acc, 2), C=best_c, published_best=PUBLISHED_BEST[task])
    (ROOT / 'results').mkdir(exist_ok=True)
    out = ROOT / 'results' / 'probe_linear.json'
    prev = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**prev, **res}, indent=1))
if __name__ == '__main__':
    main()
