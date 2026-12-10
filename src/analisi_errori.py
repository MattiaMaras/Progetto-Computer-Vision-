# uso: python src/analisi_errori.py pose_v5_best.pth
import sys

import numpy as np
import pandas as pd
import torch

from config import CFG, CHECKPOINT_DIR, FLIP_PAIRS, TRAIN_IMG_DIR, TRAIN_PKL, get_device, set_seed
from data import df_to_gt_dict, load_annotations, split_by_video
from detector import cached_detections
from evaluation import compute_head_size, match_people
from pose_data import box_center_size
from predict import build_predictions, detector_boxes, load_model

GRUPPI = {"caviglie": [0, 5], "ginocchia": [1, 4], "anche": [2, 3], "testa e collo": [8, 9],
          "spalle": [12, 13], "gomiti": [11, 14], "polsi": [10, 15]}
OPPOSTO = {a: b for a, b in FLIP_PAIRS} | {b: a for a, b in FLIP_PAIRS}


def righe_errori(gt, preds):
    rows = []
    for name, persons in gt.items():
        pred = {k: p for k, p in preds[name].items() if p["scores"] >= CFG["det_score_thresh"]}
        keys = list(pred)
        gt_b = torch.tensor([p["bbox"] for p in persons.values()]).reshape(-1, 4)
        pr_b = torch.tensor([pred[k]["bbox"] for k in keys]).reshape(-1, 4)
        matched = dict(match_people(gt_b, pr_b)) if keys else {}
        for i, p in enumerate(persons.values()):
            kp = np.asarray(p["keypoints"]) - 1
            head = compute_head_size(p["head_bbox"])
            if i in matched:
                box = pred[keys[matched[i]]]["bbox"]
                kp_pred = np.asarray(pred[keys[matched[i]]]["keypoints"])
                center, size = box_center_size(box)
            for j, v in enumerate(p["visibility"]):
                if v < 0 or j in (6, 7):
                    continue
                r = {"giunto": j, "visibile": v == 1, "testa_px": head, "trovata": i in matched}
                if i in matched:
                    r["errore"] = np.linalg.norm(kp[j] - kp_pred[j]) / head
                    r["fuori"] = bool(np.any(np.abs(kp[j] - center) > size / 2))
                    if j in OPPOSTO:
                        r["errore_scambio"] = np.linalg.norm(kp[OPPOSTO[j]] - kp_pred[j]) / head
                else:
                    r["errore"], r["fuori"] = np.inf, False
                rows.append(r)
    return pd.DataFrame(rows)


def main(ckpt="pose_v5_best.pth"):
    set_seed()
    device = get_device()
    model = load_model(CHECKPOINT_DIR / ckpt, device)
    _, va = split_by_video(load_annotations(TRAIN_PKL))
    names = va.image_name.unique().tolist()
    gt = df_to_gt_dict(va)
    dets = cached_detections("val", TRAIN_IMG_DIR, names, device)
    preds = build_predictions(model, names, detector_boxes(dets, names), TRAIN_IMG_DIR, device)

    df = righe_errori(gt, preds)
    df["ok"] = df.errore <= 0.1
    df["gruppo"] = df.giunto.map({j: g for g, js in GRUPPI.items() for j in js})
    print(f"keypoint valutati {len(df)}, pckh@0.1 {df.ok.mean():.4f}, persone non trovate "
          f"{(~df.trovata).sum()} keypoint\n")

    tab = df.groupby("gruppo", sort=False).agg(
        n=("ok", "size"), pckh=("ok", "mean"),
        pckh_02=("errore", lambda e: (e <= 0.2).mean()), pckh_05=("errore", lambda e: (e <= 0.5).mean()),
        coperti=("visibile", lambda v: 1 - v.mean()), fuori_ritaglio=("fuori", "mean"))
    print("per gruppo di giunti (soglie 0.1 / 0.2 / 0.5, quota coperti, quota fuori dal ritaglio)")
    print(tab.round(3).to_string(), "\n")

    print("pckh@0.1 visibili / coperti")
    print(df.groupby(["gruppo", "visibile"], sort=False).ok.mean().unstack().round(3).to_string(), "\n")

    print("pckh@0.1 dentro / fuori dal ritaglio")
    print(df.groupby(["gruppo", "fuori"], sort=False).ok.agg(["mean", "size"]).unstack().round(3).to_string(), "\n")

    df["taglia"] = pd.qcut(df.testa_px, 4, labels=["piccole", "medio-piccole", "medio-grandi", "grandi"])
    print("pckh@0.1 per quartile della taglia della testa (px)")
    print(df.groupby("taglia", observed=True).agg(testa_px=("testa_px", "median"), pckh=("ok", "mean")).round(3)
          .to_string(), "\n")

    lontani = df[df.errore > 0.5]
    scambi = lontani.errore_scambio <= 0.2
    print(f"errori grossi (> 0.5 teste): {len(lontani) / len(df):.3f} dei keypoint; di questi "
          f"{scambi.mean():.3f} sono vicini al giunto dell'altro lato (scambio destra/sinistra)")
    print((lontani.assign(scambio=scambi).groupby("gruppo", sort=False).scambio.agg(["mean", "size"])
           .round(3).to_string()))


if __name__ == "__main__":
    main(*sys.argv[1:])
