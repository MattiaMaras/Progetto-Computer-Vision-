# uso: python src/predict.py val   oppure   python src/predict.py test
import sys

import torch
from torch.utils.data import DataLoader

from baseline0 import log_experiment
from config import (CFG, CHECKPOINT_DIR, FLIP_PAIRS, OUTPUT_DIR, TEST_IMG_DIR, TEST_PKL, TRAIN_IMG_DIR,
                    TRAIN_PKL, get_device, set_seed)
from data import df_to_gt_dict, load_annotations, split_by_video
from detector import cached_detections
from evaluation import check_predictions, compute_metrics, save_predictions
from model import PoseNet
from pose_data import BoxCrops, decode_heatmaps


@torch.no_grad()
def predict_keypoints(model, items, img_dir, device):
    loader = DataLoader(BoxCrops(items, img_dir), batch_size=64, shuffle=False,
                        num_workers=CFG["num_workers"], persistent_workers=False)
    model.eval()
    out = []
    for x, inv in loader:
        x = x.to(device)
        hm = model(x).cpu()
        if CFG["flip_test"]:
            hm_f = model(x.flip(3)).cpu().flip(3)
            for a, b in FLIP_PAIRS:
                hm_f[:, [a, b]] = hm_f[:, [b, a]]
            hm = (hm + hm_f) / 2
        out.append(decode_heatmaps(hm, inv))
    return torch.cat(out).numpy() if out else []


def build_predictions(model, image_names, boxes_per_image, img_dir, device):
    items, owners = [], []
    for name in image_names:
        for box, score in boxes_per_image[name]:
            items.append((name, box))
            owners.append((name, box, score))
    kps = predict_keypoints(model, items, img_dir, device)
    preds = {name: {} for name in image_names}
    for (name, box, score), kp in zip(owners, kps):
        preds[name][str(len(preds[name]))] = {"bbox": [float(v) for v in box], "scores": float(score),
                                             "keypoints": kp.tolist()}
    return preds


def detector_boxes(dets, image_names, thresh=CFG["det_score_thresh"]):
    out = {}
    for name in image_names:
        boxes, scores = dets[name]
        keep = scores >= thresh
        out[name] = [(b.numpy(), float(s)) for b, s in zip(boxes[keep], scores[keep])]
    return out


def gt_boxes(gt):
    return {name: [(p["bbox"], 1.0) for p in persons.values()] for name, persons in gt.items()}


def load_model(path, device):
    model = PoseNet(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu")["model"])
    return model.to(device)


def main(split, ckpt="pose_v1_best.pth", exp_id=None, change=""):
    set_seed()
    device = get_device()
    model = load_model(CHECKPOINT_DIR / ckpt, device)
    tr, va = split_by_video(load_annotations(TRAIN_PKL))

    if split == "val":
        names = va.image_name.unique().tolist()
        gt = df_to_gt_dict(va)
        dets = cached_detections("val", TRAIN_IMG_DIR, names, device)
        preds = build_predictions(model, names, detector_boxes(dets, names), TRAIN_IMG_DIR, device)
        check_predictions(gt, preds)
        print("box del detector")
        r = compute_metrics(gt, preds)
        print("box veri")
        r_gt = compute_metrics(gt, build_predictions(model, names, gt_boxes(gt), TRAIN_IMG_DIR, device))
        print("pckh per giunto:", {i: round(v, 3) for i, v in enumerate(r["pckh_per_joint"].tolist())})
        if exp_id:
            log_experiment(exp_id, change, f"ckpt={ckpt}", r["detection_recall"], r["pckh_mean"],
                           f"box veri: pckh {r_gt['pckh_mean']:.4f}")
    else:
        test_df = load_annotations(TEST_PKL)
        names = test_df.image_name.unique().tolist()
        dets = cached_detections("test", TEST_IMG_DIR, names, device)
        preds = build_predictions(model, names, detector_boxes(dets, names), TEST_IMG_DIR, device)
        check_predictions({n: None for n in names}, preds)
        path = OUTPUT_DIR / f"predictions_{ckpt.split('.')[0]}_test.json"
        save_predictions(preds, path)
        print(f"salvato {path}: {len(preds)} immagini, {sum(len(p) for p in preds.values())} persone")


if __name__ == "__main__":
    args = sys.argv[1:] + [None] * 4
    main(args[0] or "val", args[1] or "pose_v1_best.pth", args[2], args[3] or "")
