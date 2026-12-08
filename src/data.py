"""Caricamento delle annotazioni, split per video, Dataset.

Convenzioni (Lezione 20, sez. "Il dataset"):
- keypoint della ground truth 1-based (MATLAB) -> qui si sottrae 1;
- bounding box già 0-based, nel formato [x1, y1, x2, y2];
- visibilità: 1 visibile, 0 annotato ma coperto, -1 non annotato (coordinate NaN).
"""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from config import CFG, FLIP_PAIRS, SEED


def load_annotations(pkl_path):
    """Una riga = una persona in un'immagine."""
    return pd.read_pickle(pkl_path)


def to_zero_based(keypoints):
    """[L20 - Coordinate 1-based e 0-based] MATLAB -> Python. I NaN restano NaN."""
    return np.asarray(keypoints, dtype=np.float32) - 1.0


def split_by_video(df, val_size=CFG["val_size"], seed=SEED):
    """[L20 - Lo split: per video] Tutti i frame di uno stesso video nello stesso insieme.

    Il gruppo è vidx; dove manca, l'immagine stessa (così le persone di una
    stessa immagine non finiscono in insiemi diversi).
    """
    groups = df["vidx"].astype("Int64").astype(str).where(df["vidx"].notna(),
                                                          "img_" + df["image_name"])
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr_idx, va_idx = next(gss.split(df, groups=groups))
    tr, va = df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True)
    assert set(groups.iloc[tr_idx]).isdisjoint(groups.iloc[va_idx])   # nessun video in comune
    return tr, va


def df_to_gt_dict(df):
    """Ground truth nello stesso formato di test_gt.json (keypoint lasciati 1-based).

    Serve per valutare sul validation con la stessa funzione della docente.
    """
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
    """Box [x1, y1, x2, y2] allargato di `factor` attorno al centro."""
    x1, y1, x2, y2 = bbox
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) * factor, (y2 - y1) * factor
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


def compute_box_coverage(df, factor=1.0):
    """Frazione dei keypoint annotati (visibilità >= 0) che cadono dentro il box allargato."""
    inside, total = 0, 0
    for row in df.itertuples():
        kp, valid = to_zero_based(row.keypoints), np.asarray(row.visibility) >= 0
        x1, y1, x2, y2 = enlarge_box(row.bbox, factor)
        k = kp[valid]
        inside += int(((k[:, 0] >= x1) & (k[:, 0] <= x2) & (k[:, 1] >= y1) & (k[:, 1] <= y2)).sum())
        total += int(valid.sum())
    return inside / total


def hflip_keypoints(kp, vis, width):
    """Flip orizzontale di keypoint 0-based in un'immagine larga `width` pixel.

    x' = (width - 1) - x, poi si scambiano le coppie destra/sinistra:
    dopo il flip il polso destro della persona sta dove prima c'era il sinistro.
    """
    kp, vis = kp.copy(), vis.copy()
    kp[:, 0] = (width - 1) - kp[:, 0]
    for a, b in FLIP_PAIRS:
        kp[[a, b]] = kp[[b, a]]
        vis[[a, b]] = vis[[b, a]]
    return kp, vis


class MPIIPersons(Dataset):
    """[NB: Neural_Networks.ipynb, L12] Dataset per persona: immagine intera + annotazioni 0-based.

    Il ritaglio attorno alla persona e le heatmap si aggiungono con il modello di posa.
    """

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
            "keypoints": to_zero_based(row.keypoints),            # 16 x 2, NaN se non annotato
            "visibility": np.asarray(row.visibility, dtype=np.int64),
            "bbox": np.asarray(row.bbox, dtype=np.float32),      # già 0-based
            "image_name": row.image_name,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
