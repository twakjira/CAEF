import argparse
import glob
import json
import pathlib
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from hct import data as hd
from hct.component import LEVEL_MAP
RECON = hd.RECON
CACHE = ROOT / 'data' / 'img288'
CACHE68 = CACHE
CAFFE_MEAN_BGR = np.array([103.939, 116.779, 123.68], np.float32)
BACKBONES = {'resnet50': 'resnet50.a1_in1k', 'vitb16': 'vit_base_patch16_224.augreg2_in21k_ft_in1k'}

def phinet_task7(exclude):
    R = pd.read_parquet(ROOT / 'data' / 'phinet_index.parquet')
    R = R[R.task == 'task7']
    out = {}
    for split in ('train', 'test'):
        g = R[R.split == split]
        if split == 'train':
            g = g[~g.hash.isin(set(exclude))]
        X = np.load(glob.glob(str(ROOT / 'data' / 'raw' / '**' / f'task7_X_{split}.npy'), recursive=True)[0], mmap_mode='r')
        x = np.asarray(X[g.idx.values], np.float32) + CAFFE_MEAN_BGR
        out[split] = (np.clip(np.rint(x[..., ::-1]), 0, 255).astype(np.uint8), LEVEL_MAP[g.y.values])
    return out

class Arrays(torch.utils.data.Dataset):

    def __init__(self, X, y, train, mean, std):
        import torchvision.transforms as T
        (self.X, self.y) = (X, y)
        aug = [T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip()] if train else []
        self.tf = T.Compose(aug + [T.ToTensor(), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return (self.tf(Image.fromarray(self.X[i])), int(self.y[i]))

class Photos(torch.utils.data.Dataset):

    def __init__(self, paths, mean, std):
        import torchvision.transforms as T
        self.paths = paths
        self.tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        try:
            im = Image.open(p).convert('RGB')
        except Exception:
            im = Image.new('RGB', (288, 288))
        return self.tf(im.resize((224, 224), Image.BILINEAR))

def cached_path(p):
    a = CACHE68 / (p.replace('/', '__') + '.jpg')
    return a if a.exists() else CACHE / (p.replace('/', '__') + '.jpg')

def ensure_cache(paths):
    from concurrent.futures import ProcessPoolExecutor
    missing = [p for p in paths if not cached_path(p).exists()]
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(16) as ex:
        list(ex.map(_cache_one, missing, chunksize=16))

def _cache_one(p):
    import pillow_heif
    from PIL import ImageOps
    pillow_heif.register_heif_opener()
    try:
        im = Image.open(RECON / p)
        if im.format == 'JPEG':
            im.draft('RGB', (512, 512))
        im = ImageOps.exif_transpose(im).convert('RGB')
    except Exception:
        return
    (w, h) = im.size
    s = 288 / min(w, h)
    im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC).save(CACHE / (p.replace('/', '__') + '.jpg'), quality=90)

def main():
    import timm
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=15)
    a = ap.parse_args()
    excl = json.loads((ROOT / 'results' / 'leakage' / 'exclude_hashes.json').read_text())
    D = phinet_task7(excl)
    idx = hd.load_views()[0]
    ensure_cache(idx.path.tolist())
    out = ROOT / 'results' / 'phinet_cnn'
    out.mkdir(parents=True, exist_ok=True)
    (probs, accs) = ([], [])
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        net = timm.create_model(BACKBONES[a.arch], pretrained=True, num_classes=4).cuda()
        cfg = net.pretrained_cfg
        dl = torch.utils.data.DataLoader(Arrays(*D['train'], True, cfg['mean'], cfg['std']), batch_size=64, shuffle=True, num_workers=8, drop_last=True)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001 if a.arch == 'resnet50' else 3e-05, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=opt.param_groups[0]['lr'], total_steps=a.epochs * len(dl))
        for ep in range(a.epochs):
            net.train()
            for (x, y) in dl:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = nn.functional.cross_entropy(net(x.cuda()), y.cuda(), label_smoothing=0.1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        net.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            te = torch.utils.data.DataLoader(Arrays(*D['test'], False, cfg['mean'], cfg['std']), batch_size=256, num_workers=8)
            pred = torch.cat([net(x.cuda()).argmax(1).cpu() for (x, _) in te]).numpy()
            accs.append(float((pred == D['test'][1]).mean()))
            ph = torch.utils.data.DataLoader(Photos([cached_path(p) for p in idx.path], cfg['mean'], cfg['std']), batch_size=256, num_workers=12)
            probs.append(torch.cat([net(x.cuda()).float().softmax(1).cpu() for x in ph]).numpy())
    np.save(out / f'{a.arch}_photo_level_probs.npy', np.stack(probs).astype(np.float16))
    (out / f'{a.arch}_phinet_acc.json').write_text(json.dumps(dict(acc=accs, mean=float(np.mean(accs)), sd=float(np.std(accs)))))
if __name__ == '__main__':
    main()
