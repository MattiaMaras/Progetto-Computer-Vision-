# uso: python src/baseline0.py val   oppure   python src/baseline0.py test
import csv
import sys
from datetime import date

import numpy as np

from config import (CFG, OUTPUT_DIR, TEST_IMG_DIR, TEST_PKL, TRAIN_IMG_DIR, TRAIN_PKL,
                    get_device, set_seed)
from data import df_to_gt_dict, load_annotations, split_by_video, to_zero_based
from detector import cached_detections
from evaluation import check_predictions, compute_metrics, save_predictions


def mean_pose(df):
    rel = []
    for row in df.itertuples():
        kp = to_zero_based(row.keypoints)
        kp[np.asarray(row.visibility) < 0] = np.nan
        x1, y1, x2, y2 = row.bbox
        rel.append((kp - [x1, y1]) / [x2 - x1, y2 - y1])
    return np.nanmean(np.stack(rel), axis=0)


def pose_in_box(rel_pose, box):
    x1, y1, x2, y2 = box
    return rel_pose * [x2 - x1, y2 - y1] + [x1, y1]


def make_predictions(image_names, dets, rel_pose, score_thresh=CFG["det_score_thresh"]):
    preds = {}
    for name in image_names:
        boxes, scores = dets[name]
        keep = scores >= score_thresh
        preds[name] = {str(j): {"bbox": [float(v) for v in b],
                                "scores": float(s),
                                "keypoints": pose_in_box(rel_pose, b.numpy()).tolist()}
                       for j, (b, s) in enumerate(zip(boxes[keep], scores[keep]))}
    return preds


def log_experiment(exp_id, change, hparams, recall, pckh, note):
    with open(OUTPUT_DIR / "esperimenti.csv", "a", newline="") as f:
        csv.writer(f).writerow([exp_id, date.today().isoformat(), change, hparams,
                                f"{recall:.4f}", f"{pckh:.4f}", note])


def main(split):
    set_seed()
    device = get_device()
    tr, va = split_by_video(load_annotations(TRAIN_PKL))
    rel_pose = mean_pose(tr)

    if split == "val":
        names = va.image_name.unique().tolist()
        dets = cached_detections("val", TRAIN_IMG_DIR, names, device)
        gt = df_to_gt_dict(va)
        preds = make_predictions(names, dets, rel_pose)
        check_predictions(gt, preds)
        print("baseline-0, box del detector")
        r = compute_metrics(gt, preds)

        oracle = {img: {k: {"bbox": p["bbox"], "scores": 1.0,
                            "keypoints": pose_in_box(rel_pose, np.asarray(p["bbox"])).tolist()}
                        for k, p in persons.items()} for img, persons in gt.items()}
        print("posa media con i box veri")
        r_or = compute_metrics(gt, oracle)

        low = make_predictions(names, dets, rel_pose, score_thresh=CFG["det_cache_min_score"])
        r_low = compute_metrics(gt, low, score_threshold=CFG["det_cache_min_score"], verbose=False)
        print(f"recall con score >= {CFG['det_cache_min_score']}: {r_low['detection_recall']:.4f}")

        print("pckh per giunto:", {i: round(v, 3) for i, v in enumerate(r["pckh_per_joint"].tolist())})
        log_experiment("B0", "faster rcnn v2 coco senza training + posa media",
                       f"det_score>={CFG['det_score_thresh']}", r["detection_recall"], r["pckh_mean"],
                       f"box veri: pckh {r_or['pckh_mean']:.4f}; recall con score>=0.05 "
                       f"{r_low['detection_recall']:.4f}")
    else:
        # sul test solo predizioni e controllo del formato, niente metriche
        test_df = load_annotations(TEST_PKL)
        names = test_df.image_name.unique().tolist()
        dets = cached_detections("test", TEST_IMG_DIR, names, device)
        preds = make_predictions(names, dets, rel_pose)
        check_predictions({n: None for n in names}, preds)
        path = OUTPUT_DIR / "predictions_baseline0_test.json"
        save_predictions(preds, path)
        print(f"salvato {path}: {len(preds)} immagini, {sum(len(p) for p in preds.values())} persone")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "val")
