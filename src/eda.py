"""Analisi esplorativa del dataset (solo annotazioni di TRAIN, più i conteggi del test).

Uso:  python src/eda.py   -> stampa i numeri, salva outputs/eda_stats.json e le figure.
"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from config import (FIG_DIR, KEYPOINT_NAMES, OUTPUT_DIR, SKELETON, TEST_PKL, TRAIN_IMG_DIR,
                    TRAIN_PKL, set_seed)
from data import compute_box_coverage, load_annotations, split_by_video, to_zero_based
from evaluation import compute_head_size


def draw_person(ax, row, color="lime"):
    kp, vis = to_zero_based(row.keypoints), np.asarray(row.visibility)
    x1, y1, x2, y2 = row.bbox
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="yellow", lw=1.5))
    hx1, hy1, hx2, hy2 = row.head_bbox
    ax.add_patch(plt.Rectangle((hx1, hy1), hx2 - hx1, hy2 - hy1, fill=False, ec="cyan", lw=1))
    for a, b in SKELETON:
        if vis[a] >= 0 and vis[b] >= 0:
            ax.plot(kp[[a, b], 0], kp[[a, b], 1], color=color, lw=2)
    for v, marker in [(1, "o"), (0, "x")]:          # visibili pieni, coperti con la croce
        m = vis == v
        ax.scatter(kp[m, 0], kp[m, 1], c="red", s=12, marker=marker, zorder=3)


def main():
    set_seed()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tr, te = load_annotations(TRAIN_PKL), load_annotations(TEST_PKL)
    s = {}

    for name, d in [("train", tr), ("test", te)]:
        s[name] = {"persone": len(d), "immagini": d.image_name.nunique(), "video": d.vidx.nunique(),
                   "vidx_mancanti": int(d.vidx.isna().sum()),
                   "persone_per_immagine": dict(sorted(Counter(d.groupby("image_name").size()).items()))}
    s["video_in_comune_train_test"] = len(set(tr.vidx) & set(te.vidx))

    # visibilità per giunto
    vis = np.stack(tr.visibility.to_numpy())
    s["visibilita_globale"] = {str(v): float((vis == v).mean()) for v in (1, 0, -1)}
    s["visibilita_per_giunto"] = {n: {str(v): float((vis[:, j] == v).mean()) for v in (1, 0, -1)}
                                  for j, n in enumerate(KEYPOINT_NAMES)}

    # dimensioni delle immagini (si legge solo l'header)
    sizes = Counter(Image.open(TRAIN_IMG_DIR / n).size for n in tr.image_name.unique())
    s["dimensioni_immagini_top5"] = {f"{w}x{h}": c for (w, h), c in sizes.most_common(5)}
    s["dimensioni_immagini_diverse"] = len(sizes)

    # box, testa e scala
    bb = np.stack(tr.bbox.apply(np.asarray).to_numpy())
    assert (bb[:, 2] > bb[:, 0]).all() and (bb[:, 3] > bb[:, 1]).all()   # formato [x1, y1, x2, y2]
    bh, bw = bb[:, 3] - bb[:, 1], bb[:, 2] - bb[:, 0]
    head = np.array([compute_head_size(h) for h in tr.head_bbox])
    q = lambda x: {k: float(np.percentile(x, p)) for k, p in [("p5", 5), ("mediana", 50), ("p95", 95)]}
    s["altezza_box_px"], s["larghezza_box_px"] = q(bh), q(bw)
    s["head_size_px"] = q(head)
    s["soglia_pckh01_px"] = q(0.1 * head)
    s["head_size_su_altezza_box"] = q(head / bh)

    # quanti keypoint annotati cadono fuori dal box della docente (serve per il ritaglio)
    s["keypoint_dentro_il_box"] = {f"x{f}": compute_box_coverage(tr, f) for f in (1.0, 1.1, 1.25, 1.4)}

    # split per video
    tr_s, va_s = split_by_video(tr)
    s["split"] = {n: {"persone": len(d), "immagini": d.image_name.nunique(), "video": d.vidx.nunique()}
                  for n, d in [("train", tr_s), ("val", va_s)]}

    with open(OUTPUT_DIR / "eda_stats.json", "w") as f:
        json.dump(s, f, indent=2, ensure_ascii=False)
    print(json.dumps(s, indent=2, ensure_ascii=False))

    # figura 1: esempi con box, testa e scheletro
    rng = np.random.default_rng(0)
    names = rng.choice(tr.image_name.unique(), 6, replace=False)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, n in zip(axes.ravel(), names):
        ax.imshow(Image.open(TRAIN_IMG_DIR / n))
        for row in tr[tr.image_name == n].itertuples():
            draw_person(ax, row)
        ax.set_title(n, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_esempi.png", dpi=110)

    # figura 2: visibilità per giunto
    fig, ax = plt.subplots(figsize=(11, 4))
    left = np.zeros(len(KEYPOINT_NAMES))
    for v, c, lab in [(1, "tab:green", "visibile (1)"), (0, "tab:orange", "coperto (0)"),
                      (-1, "tab:gray", "non annotato (-1)")]:
        frac = (vis == v).mean(0)
        ax.barh(KEYPOINT_NAMES, frac, left=left, color=c, label=lab)
        left += frac
    ax.invert_yaxis()
    ax.set_xlabel("frazione delle persone di train")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_visibilita.png", dpi=110)


if __name__ == "__main__":
    main()
