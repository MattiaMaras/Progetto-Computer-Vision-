import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from config import CFG, FLIP_PAIRS, SEED


def load_annotations(pkl_path):
    return pd.read_pickle(pkl_path)


def to_zero_based(keypoints):
    # i keypoint sono 1-based (matlab), le bbox no
    return np.asarray(keypoints, dtype=np.float32) - 1.0


def split_by_video(df, val_size=CFG["val_size"], seed=SEED):
    groups = df["vidx"].astype("Int64").astype(str).where(df["vidx"].notna(),
                                                          "img_" + df["image_name"])
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr_idx, va_idx = next(gss.split(df, groups=groups))
    tr, va = df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True)
    assert set(groups.iloc[tr_idx]).isdisjoint(groups.iloc[va_idx])
    return tr, va


def df_to_gt_dict(df):
    # stesso formato di test_gt.json, keypoint lasciati 1-based
    gt = {}
    for img_name, group in df.groupby("image_name", sort=False):
        gt[img_name] = {
            str(j): {"bbox": [float(v) for v in row.bbox],
                     "keypoints": np.asarray(row.keypoints, dtype=float).tolist(),
                     "visibility": [int(v) for v in row.visibility],
                     "head_bbox": [float(v) for v in row.head_bbox]}
            for j, row in enumerate(group.itertuples())}
    return gt


def enlarge_box(bbox, factor):
    x1, y1, x2, y2 = bbox
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * factor, (y2 - y1) * factor
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


def compute_box_coverage(df, factor=1.0):
    inside, total = 0, 0
    for row in df.itertuples():
        kp, valid = to_zero_based(row.keypoints), np.asarray(row.visibility) >= 0
        x1, y1, x2, y2 = enlarge_box(row.bbox, factor)
        k = kp[valid]
        inside += int(((k[:, 0] >= x1) & (k[:, 0] <= x2) & (k[:, 1] >= y1) & (k[:, 1] <= y2)).sum())
        total += int(valid.sum())
    return inside / total


def hflip_keypoints(kp, vis, width):
    kp, vis = kp.copy(), vis.copy()
    kp[:, 0] = (width - 1) - kp[:, 0]
    for a, b in FLIP_PAIRS:
        kp[[a, b]] = kp[[b, a]]
        vis[[a, b]] = vis[[b, a]]
    return kp, vis


class MPIIPersons(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample = {
            "image": Image.open(self.img_dir / row.image_name).convert("RGB"),
            "keypoints": to_zero_based(row.keypoints),
            "visibility": np.asarray(row.visibility, dtype=np.int64),
            "bbox": np.asarray(row.bbox, dtype=np.float32),
            "image_name": row.image_name,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
