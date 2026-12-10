import os
import pathlib
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from hct import data as hd
RECON = pathlib.Path(os.environ.get('CAEF_SURVEY_ROOT', 'survey_data'))
OUT = ROOT / 'data' / 'recon_views'
Image.MAX_IMAGE_PIXELS = None
VIEWS = [(0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 0.5, 0.5), (0.0, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5)]

def photo_index():
    return hd.photos()[['building_id', 'path', 'dataset']]

class Photos(torch.utils.data.Dataset):

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            im = Image.open(self.paths[i])
            if im.format == 'JPEG':
                im.draft('RGB', (1024, 1024))
            im = ImageOps.exif_transpose(im).convert('RGB')
            ok = 1
        except Exception:
            (im, ok) = (Image.new('RGB', (448, 448)), 0)
        (w, h) = im.size
        (a, s) = ([], [])
        for (x, y, fw, fh) in VIEWS:
            c = im.crop((int(x * w), int(y * h), int((x + fw) * w), int((y + fh) * h)))
            a.append(np.asarray(c.resize((224, 224), Image.BILINEAR), np.uint8))
            s.append(np.asarray(c.resize((384, 384), Image.BICUBIC), np.uint8))
        return (torch.from_numpy(np.stack(a)), torch.from_numpy(np.stack(s)), ok)

@torch.no_grad()
def main():
    import pillow_heif
    import timm
    from transformers import AutoModel
    pillow_heif.register_heif_opener()
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    out = OUT.parent / f'recon_views_{mode}' if mode else OUT
    out.mkdir(parents=True, exist_ok=True)
    if mode:
        p = sorted((x for x in pathlib.Path(sys.argv[2]).resolve().glob('*/*') if x.suffix.lower() in ('.jpg', '.jpeg', '.heic', '.png')))
        idx = pd.DataFrame({'building_id': ['tr23:' + x.parent.name for x in p], 'path': [str(x) for x in p], 'dataset': mode})
    else:
        idx = photo_index()
    dino = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True, num_classes=0, dynamic_img_size=True).cuda().eval()
    sig = AutoModel.from_pretrained('google/siglip-so400m-patch14-384', dtype=torch.bfloat16).cuda().eval()
    mean = torch.tensor(dino.pretrained_cfg['mean']).view(1, 3, 1, 1).cuda()
    std = torch.tensor(dino.pretrained_cfg['std']).view(1, 3, 1, 1).cuda()
    (n, v) = (len(idx), len(VIEWS))
    D = np.zeros((n, v, 2048), np.float16)
    S = np.zeros((n, v, 1152), np.float16)
    ok = np.zeros(n, np.int8)
    dl = torch.utils.data.DataLoader(Photos([str(RECON / p) for p in idx.path]), batch_size=16, num_workers=12, worker_init_fn=lambda _: __import__('pillow_heif').register_heif_opener())
    k = 0
    for (a, s, m) in dl:
        b = a.shape[0]
        x = a.reshape(-1, 224, 224, 3).cuda().permute(0, 3, 1, 2).float() / 255.0
        y = s.reshape(-1, 384, 384, 3).cuda().permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast('cuda', dtype=torch.bfloat16):
            tok = dino.forward_features((x - mean) / std)
            d = torch.cat([tok[:, 0], tok[:, dino.num_prefix_tokens:].mean(1)], -1).float()
            e = sig.get_image_features(pixel_values=((y - 0.5) / 0.5).to(torch.bfloat16))
            e = e.pooler_output if hasattr(e, 'pooler_output') else e
        D[k:k + b] = d.view(b, v, -1).cpu().numpy()
        S[k:k + b] = F.normalize(e.float(), dim=-1).view(b, v, -1).cpu().numpy()
        ok[k:k + b] = m.numpy()
        k += b
    np.save(out / 'dino224.npy', D)
    np.save(out / 'siglip384.npy', S)
    idx.assign(ok=ok).to_parquet(out / 'index.parquet')
if __name__ == '__main__':
    sys.exit(main())
