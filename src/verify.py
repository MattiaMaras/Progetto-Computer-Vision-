"""Verifiche dei passi 1-3: split per video, flip, Dataset, valutazione locale.

Uso:  python src/verify.py   (termina con "TUTTE LE VERIFICHE PASSATE" o con un AssertionError)
Il test set NON viene usato: tutte le verifiche usano il train e il validation ricavato dal train.
"""
import copy
import json

import numpy as np
import torch

from config import DATA_DIR, FLIP_PAIRS, TRAIN_IMG_DIR, TRAIN_PKL, set_seed
from data import (MPIIPersons, df_to_gt_dict, hflip_keypoints, load_annotations,
                  split_by_video, to_zero_based)
from evaluation import check_predictions, compute_metrics


def load_teacher_metrics():
    """Esegue le celle di definizione di data/evaluation.ipynb e restituisce il loro namespace."""
    nb = json.load(open(DATA_DIR / "evaluation.ipynb"))
    ns = {}
    for i in (0, 3, 4):                      # import, funzioni, compute_metrics
        exec("".join(nb["cells"][i]["source"]), ns)
    return ns


def gt_as_predictions(gt, zero_based):
    """Predizioni = ground truth (score 1). Se zero_based, keypoint convertiti a 0-based."""
    preds = {}
    for img, persons in gt.items():
        preds[img] = {}
        for k, p in persons.items():
            kp = np.asarray(p["keypoints"], dtype=float) - (1.0 if zero_based else 0.0)
            preds[img][k] = {"bbox": p["bbox"], "scores": 1.0, "keypoints": kp.tolist()}
    return preds


def noisy_predictions(gt, rng):
    """Predizioni 0-based perturbate: rumore sui keypoint e sui box, persone perse,
    persone in più, score sotto soglia. Servono a esercitare tutti i rami della metrica."""
    preds = {}
    for img, persons in gt.items():
        preds[img], j = {}, 0
        for p in persons.values():
            if rng.random() < 0.1:                       # persona non trovata
                continue
            kp = np.asarray(p["keypoints"], dtype=float) - 1.0 + rng.normal(0, 6, (16, 2))
            kp = np.nan_to_num(kp, nan=0.0)              # un modello vero non produce NaN
            box = (np.asarray(p["bbox"]) + rng.normal(0, 15, 4)).tolist()
            score = float(rng.uniform(0.3, 1.0))         # alcune sotto 0.5 -> filtrate
            preds[img][str(j)] = {"bbox": box, "scores": score, "keypoints": kp.tolist()}
            j += 1
        if rng.random() < 0.2:                           # persona in più (non annotata)
            preds[img][str(j)] = {"bbox": [0.0, 0.0, 50.0, 80.0], "scores": 0.9,
                                  "keypoints": np.zeros((16, 2)).tolist()}
    return preds


def main():
    set_seed()
    df = load_annotations(TRAIN_PKL)

    # --- 1. split per video ---
    tr, va = split_by_video(df)
    assert set(tr.vidx).isdisjoint(va.vidx), "video in comune tra train e val"
    assert set(tr.image_name).isdisjoint(va.image_name), "immagini in comune tra train e val"
    assert len(tr) + len(va) == len(df)
    tr2, va2 = split_by_video(df)
    assert tr2.image_name.tolist() == tr.image_name.tolist(), "split non riproducibile"
    print(f"[ok] split: train {len(tr)} persone / {tr.vidx.nunique()} video, "
          f"val {len(va)} persone / {va.vidx.nunique()} video, nessun video in comune")

    # --- 2. flip orizzontale ---
    row = df.iloc[0]
    kp, vis = to_zero_based(row.keypoints), np.asarray(row.visibility)
    W = 1280
    kp_f, vis_f = hflip_keypoints(kp, vis, W)
    kp_ff, vis_ff = hflip_keypoints(kp_f, vis_f, W)
    assert np.allclose(kp_ff, kp, equal_nan=True) and (vis_ff == vis).all(), "doppio flip != identità"
    for a, b in FLIP_PAIRS:                              # il destro finisce dove era il sinistro, specchiato
        assert np.isclose(kp_f[a, 0], W - 1 - kp[b, 0]) or np.isnan(kp[b, 0])
    assert np.isclose(kp_f[9, 0], W - 1 - kp[9, 0])      # Head Top non ha coppia
    print("[ok] flip: doppio flip = identità, coppie destra/sinistra scambiate")

    # --- 3. Dataset ---
    ds = MPIIPersons(va, TRAIN_IMG_DIR)
    s = ds[0]
    assert s["keypoints"].shape == (16, 2) and s["visibility"].shape == (16,)
    assert np.isnan(s["keypoints"][s["visibility"] == -1]).all(), "non annotati devono essere NaN"
    print(f"[ok] Dataset: {len(ds)} campioni, immagine {s['image'].size}, keypoint 0-based")

    # --- 4. valutazione locale ---
    gt = df_to_gt_dict(va)
    teacher = load_teacher_metrics()

    # 4a. GT come predizione -> Recall 1, PCKh 1 (sia in 1-based con flag giusto, sia in 0-based)
    r = compute_metrics(gt, gt_as_predictions(gt, zero_based=True), pred_index_matlab=False, verbose=False)
    assert r["detection_recall"] == 1.0 and abs(r["pckh_mean"] - 1.0) < 1e-6, r
    r = compute_metrics(gt, gt_as_predictions(gt, zero_based=False), pred_index_matlab=True, verbose=False)
    assert r["detection_recall"] == 1.0 and abs(r["pckh_mean"] - 1.0) < 1e-6, r
    print("[ok] GT come predizione: Recall = 1.0, PCKh@0.1 = 1.0")

    # 4b. flag sbagliato: predizioni 1-based dichiarate 0-based -> errore sistematico di 1 px
    #     A 0.1 l'errore di sqrt(2) px passa quasi sempre (serve una testa < 14 px per notarlo),
    #     quindi il flag si controlla a una soglia più stretta, dove l'effetto deve vedersi.
    wrong = gt_as_predictions(gt, zero_based=False)
    r01 = compute_metrics(gt, wrong, pred_index_matlab=False, verbose=False)
    r002 = compute_metrics(gt, wrong, pchk_threshold=0.02, pred_index_matlab=False, verbose=False)
    ok002 = compute_metrics(gt, wrong, pchk_threshold=0.02, pred_index_matlab=True, verbose=False)
    assert r002["pckh_mean"] < 1.0 and abs(ok002["pckh_mean"] - 1.0) < 1e-6
    print(f"[ok] flag 1-based sbagliato: PCKh@0.1 = {r01['pckh_mean']:.4f}, "
          f"PCKh@0.02 = {r002['pckh_mean']:.4f} (con il flag giusto 1.0)")

    # 4c. confronto con il notebook originale su predizioni perturbate
    preds = noisy_predictions(gt, np.random.default_rng(0))
    check_predictions(gt, preds)
    ours = compute_metrics(gt, preds, verbose=False)
    teacher["GT_INDEX_MATLAB"], teacher["PRED_INDEX_MATLAB"] = True, False
    theirs = teacher["compute_metrics"](copy.deepcopy(gt), copy.deepcopy(preds), pchk_threshold=0.1)
    assert ours["detection_recall"] == theirs["detection_recall"]
    assert abs(ours["pckh_mean"] - theirs["pckh_mean"]) < 1e-9
    assert torch.allclose(ours["joint_ratio"], theirs["joint_ratio"])
    print(f"[ok] identica al notebook della docente: Recall {ours['detection_recall']:.4f}, "
          f"PCKh@0.1 {ours['pckh_mean']:.4f}")

    # 4d. il notebook va in KeyError se manca un'immagine: lo intercetta check_predictions
    missing = dict(list(preds.items())[1:])
    try:
        check_predictions(gt, missing)
        raise RuntimeError("check_predictions non ha segnalato l'immagine mancante")
    except AssertionError:
        print("[ok] check_predictions segnala le immagini mancanti")

    print("\nTUTTE LE VERIFICHE PASSATE")


if __name__ == "__main__":
    main()
