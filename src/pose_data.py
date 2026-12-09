import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import CFG, FLIP_PAIRS, N_KEYPOINTS
from data import to_zero_based

STRIDE = CFG["input_size"] // CFG["heatmap_size"]

to_input = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def box_center_size(bbox, factor=CFG["box_enlarge"]):
    x1, y1, x2, y2 = bbox
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float64)
    return center, max(x2 - x1, y2 - y1) * factor


def crop_matrix(center, size, rot=0.0, flip=False, out=CFG["input_size"]):
    s = out / size
    a = np.deg2rad(rot)
    m = np.array([[np.cos(a) * s, np.sin(a) * s, 0],
                  [-np.sin(a) * s, np.cos(a) * s, 0]])
    m[:, 2] = out / 2 - m[:, :2] @ center
    if flip:
        m[0] = -m[0]
        m[0, 2] += out
    return m


def invert(m):
    return np.linalg.inv(np.vstack([m, [0, 0, 1]]))[:2]


def apply(m, pts):
    return pts @ m[:, :2].T + m[:, 2]


def crop_image(img, m, out=CFG["input_size"]):
    inv = invert(m)
    return img.transform((out, out), Image.AFFINE, data=inv.flatten().tolist(), resample=Image.BILINEAR)


def make_heatmaps(kp, valid, size=CFG["heatmap_size"], sigma=CFG["sigma"]):
    grid = np.arange(size, dtype=np.float32)
    hm = np.zeros((N_KEYPOINTS, size, size), dtype=np.float32)
    weight = valid.astype(np.float32)
    for j in range(N_KEYPOINTS):
        x, y = kp[j]
        if not valid[j] or x < 0 or y < 0 or x > size - 1 or y > size - 1:
            weight[j] = 0
            continue
        hm[j] = np.exp(-((grid[None, :] - x) ** 2 + (grid[:, None] - y) ** 2) / (2 * sigma ** 2))
    return hm, weight


class PoseCrops(Dataset):
    def __init__(self, df, img_dir, train):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.img_dir / row.image_name).convert("RGB")
        kp = to_zero_based(row.keypoints).astype(np.float64)
        vis = np.array(row.visibility)

        center, size = box_center_size(row.bbox)
        rot, flip = 0.0, False
        if self.train:
            size *= np.clip(1 + np.random.randn() * CFG["scale_aug"], 1 - CFG["scale_aug"], 1 + CFG["scale_aug"])
            if np.random.rand() < CFG["rot_prob"]:
                rot = np.clip(np.random.randn() * CFG["rot_aug"], -2 * CFG["rot_aug"], 2 * CFG["rot_aug"])
            flip = np.random.rand() < CFG["flip_prob"]
        m = crop_matrix(center, size, rot, flip)

        # +0.5 / -0.5: dal centro del pixel alle coordinate continue
        kp_crop = apply(m, kp + 0.5)
        if flip:
            for a, b in FLIP_PAIRS:
                kp_crop[[a, b]] = kp_crop[[b, a]]
                vis[[a, b]] = vis[[b, a]]
        hm, weight = make_heatmaps(kp_crop / STRIDE - 0.5, vis >= 0)

        x = to_input(crop_image(img, m))
        return x, torch.from_numpy(hm), torch.from_numpy(weight)


class BoxCrops(Dataset):
    def __init__(self, items, img_dir):
        self.items = items
        self.img_dir = img_dir

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        name, bbox = self.items[idx]
        img = Image.open(self.img_dir / name).convert("RGB")
        m = crop_matrix(*box_center_size(bbox))
        return to_input(crop_image(img, m)), torch.from_numpy(invert(m))


def decode_heatmaps(hm, inv):
    n, k, h, w = hm.shape
    idx = hm.reshape(n, k, -1).argmax(-1)
    px, py = idx % w, idx // w
    xy = torch.stack([px, py], -1).float()
    if CFG["subpixel"]:
        b, j = torch.arange(n)[:, None], torch.arange(k)[None]
        dx = hm[b, j, py, (px + 1).clamp(max=w - 1)] - hm[b, j, py, (px - 1).clamp(min=0)]
        dy = hm[b, j, (py + 1).clamp(max=h - 1), px] - hm[b, j, (py - 1).clamp(min=0), px]
        xy += 0.25 * torch.stack([dx.sign(), dy.sign()], -1)
    crop = (xy + 0.5) * STRIDE
    inv = inv.float()
    orig = crop @ inv[:, :, :2].transpose(1, 2) + inv[:, None, :, 2]
    return orig - 0.5
