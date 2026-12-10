# controlli su split, flip, dataset e valutazione (usa solo il train)
import copy
import json

import numpy as np
import torch
from PIL import Image

from config import DATA_DIR, FLIP_PAIRS, TRAIN_IMG_DIR, TRAIN_PKL, set_seed
from data import (MPIIPersons, df_to_gt_dict, hflip_keypoints, load_annotations,
                  split_by_video, to_zero_based)
from evaluation import check_predictions, compute_metrics
from pose_data import (STRIDE, apply, box_center_size, crop_image, crop_matrix, decode_heatmaps, invert,
                       make_heatmaps)


def load_teacher_metrics():
    nb = json.load(open(DATA_DIR / "evaluation.ipynb"))
    ns = {}
    for i in (0, 3, 4):
        exec("".join(nb["cells"][i]["source"]), ns)
    return ns


def gt_as_predictions(gt, zero_based):
    preds = {}
    for img, persons in gt.items():
        preds[img] = {}
        for k, p in persons.items():
            kp = np.asarray(p["keypoints"], dtype=float) - (1.0 if zero_based else 0.0)
            preds[img][k] = {"bbox": p["bbox"], "scores": 1.0, "keypoints": kp.tolist()}
    return preds


def noisy_predictions(gt, rng):
    preds = {}
    for img, persons in gt.items():
        preds[img], j = {}, 0
        for p in persons.values():
            if rng.random() < 0.1:
                continue
            kp = np.asarray(p["keypoints"], dtype=float) - 1.0 + rng.normal(0, 6, (16, 2))
            kp = np.nan_to_num(kp, nan=0.0)
            box = (np.asarray(p["bbox"]) + rng.normal(0, 15, 4)).tolist()
            score = float(rng.uniform(0.3, 1.0))
            preds[img][str(j)] = {"bbox": box, "scores": score, "keypoints": kp.tolist()}
            j += 1
        if rng.random() < 0.2:
            preds[img][str(j)] = {"bbox": [0.0, 0.0, 50.0, 80.0], "scores": 0.9,
                                  "keypoints": np.zeros((16, 2)).tolist()}
    return preds


def heatmap_round_trip(df):
    preds = {}
    for row in df.itertuples():
        m = crop_matrix(*box_center_size(row.bbox))
        kp = apply(m, to_zero_based(row.keypoints).astype(np.float64) + 0.5)
        hm, _ = make_heatmaps(kp / STRIDE - 0.5, np.asarray(row.visibility) >= 0)
        dec = decode_heatmaps(torch.from_numpy(hm)[None], torch.from_numpy(invert(m))[None])[0]
        p = preds.setdefault(row.image_name, {})
        p[str(len(p))] = {"bbox": list(map(float, row.bbox)), "scores": 1.0, "keypoints": dec.tolist()}
    return preds


def flip_test_alignment(row):
    center, size = box_center_size(row.bbox)
    m, mf = crop_matrix(center, size), crop_matrix(center, size, flip=True)
    img = Image.open(TRAIN_IMG_DIR / row.image_name).convert("RGB")
    diff = np.abs(np.asarray(crop_image(img, mf), dtype=float) - np.asarray(crop_image(img, m))[:, ::-1]).mean()
    kp = to_zero_based(row.keypoints).astype(np.float64) + 0.5
    vis = np.asarray(row.visibility) >= 0
    hm, _ = make_heatmaps(apply(m, kp) / STRIDE - 0.5, vis)
    hm_f, _ = make_heatmaps(apply(mf, kp) / STRIDE - 0.5, vis)
    hm_f = hm_f[:, :, ::-1].copy()
    return diff, np.abs(hm - hm_f).max()


def main():
    set_seed()
    df = load_annotations(TRAIN_PKL)

    tr, va = split_by_video(df)
    assert set(tr.vidx).isdisjoint(va.vidx)
    assert set(tr.image_name).isdisjoint(va.image_name)
    assert len(tr) + len(va) == len(df)
    tr2, _ = split_by_video(df)
    assert tr2.image_name.tolist() == tr.image_name.tolist()
    print(f"[ok] split: train {len(tr)} persone / {tr.vidx.nunique()} video, "
          f"val {len(va)} persone / {va.vidx.nunique()} video")

    row = df.iloc[0]
    kp, vis = to_zero_based(row.keypoints), np.asarray(row.visibility)
    W = 1280
    kp_f, vis_f = hflip_keypoints(kp, vis, W)
    kp_ff, vis_ff = hflip_keypoints(kp_f, vis_f, W)
    assert np.allclose(kp_ff, kp, equal_nan=True) and (vis_ff == vis).all()
    for a, b in FLIP_PAIRS:
        assert np.isclose(kp_f[a, 0], W - 1 - kp[b, 0]) or np.isnan(kp[b, 0])
    assert np.isclose(kp_f[9, 0], W - 1 - kp[9, 0])
    print("[ok] flip")

    ds = MPIIPersons(va, TRAIN_IMG_DIR)
    s = ds[0]
    assert s["keypoints"].shape == (16, 2) and s["visibility"].shape == (16,)
    assert np.isnan(s["keypoints"][s["visibility"] == -1]).all()
    print(f"[ok] dataset: {len(ds)} campioni")

    gt = df_to_gt_dict(va)
    teacher = load_teacher_metrics()

    r = compute_metrics(gt, gt_as_predictions(gt, zero_based=True), pred_index_matlab=False, verbose=False)
    assert r["detection_recall"] == 1.0 and abs(r["pckh_mean"] - 1.0) < 1e-6, r
    r = compute_metrics(gt, gt_as_predictions(gt, zero_based=False), pred_index_matlab=True, verbose=False)
    assert r["detection_recall"] == 1.0 and abs(r["pckh_mean"] - 1.0) < 1e-6, r
    print("[ok] gt come predizione: recall 1, pckh 1")

    wrong = gt_as_predictions(gt, zero_based=False)
    r01 = compute_metrics(gt, wrong, pred_index_matlab=False, verbose=False)
    r002 = compute_metrics(gt, wrong, pchk_threshold=0.02, pred_index_matlab=False, verbose=False)
    ok002 = compute_metrics(gt, wrong, pchk_threshold=0.02, pred_index_matlab=True, verbose=False)
    assert r002["pckh_mean"] < 1.0 and abs(ok002["pckh_mean"] - 1.0) < 1e-6
    print(f"[ok] flag 1-based sbagliato: pckh@0.1 = {r01['pckh_mean']:.4f}, "
          f"pckh@0.02 = {r002['pckh_mean']:.4f}")

    preds = noisy_predictions(gt, np.random.default_rng(0))
    check_predictions(gt, preds)
    ours = compute_metrics(gt, preds, verbose=False)
    teacher["GT_INDEX_MATLAB"], teacher["PRED_INDEX_MATLAB"] = True, False
    theirs = teacher["compute_metrics"](copy.deepcopy(gt), copy.deepcopy(preds), pchk_threshold=0.1)
    assert ours["detection_recall"] == theirs["detection_recall"]
    assert abs(ours["pckh_mean"] - theirs["pckh_mean"]) < 1e-9
    assert torch.allclose(ours["joint_ratio"], theirs["joint_ratio"])
    print(f"[ok] uguale al notebook: recall {ours['detection_recall']:.4f}, "
          f"pckh {ours['pckh_mean']:.4f}")

    missing = dict(list(preds.items())[1:])
    try:
        check_predictions(gt, missing)
        raise RuntimeError("immagine mancante non segnalata")
    except AssertionError:
        print("[ok] check_predictions trova le immagini mancanti")

    rt = heatmap_round_trip(va)
    r_rt = compute_metrics(gt, rt, verbose=False)
    assert r_rt["pckh_mean"] > 0.95
    print(f"[ok] heatmap target -> argmax -> immagine: pckh@0.1 {r_rt['pckh_mean']:.4f}")

    img_diff, hm_diff = flip_test_alignment(va.iloc[0])
    assert img_diff < 1 and hm_diff < 1e-6
    print(f"[ok] flip test: ritaglio specchiato = specchio del ritaglio (diff {img_diff:.3f}), "
          f"heatmap riallineate (diff {hm_diff:.1e})")

    print("\ntutto ok")


if __name__ == "__main__":
    main()
