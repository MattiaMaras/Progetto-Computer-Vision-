"""Valutazione: copia fedele di data/evaluation.ipynb (notebook della docente).

Unica differenza: GT_INDEX_MATLAB e PRED_INDEX_MATLAB sono argomenti invece di
variabili globali. La logica (filtro sullo score, Hungarian con IoU >= 0.5,
PCKh mascherata con visibilità >= 0, esclusione di Pelvis e Thorax, media pesata
per giunto) è identica; verify.py lo controlla confrontando i risultati con
quelli del notebook originale.
"""
import json

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

from config import EVAL_EXCLUDED_JOINTS, KEYPOINT_NAMES


def match_people(gt_boxes, pred_boxes, iou_threshold=0.5):
    # [L20 - Passo 2] Hungarian sulla matrice di IoU, poi si tengono le coppie con IoU >= soglia
    ious = box_iou(gt_boxes, pred_boxes).cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(-ious)
    return [(i, j) for i, j in zip(row_ind, col_ind) if ious[i, j] >= iou_threshold]


def compute_pckh(kpnt_gt, kpnt_pred, head_size, visibility, threshold=0.5,
                 gt_index_matlab=True, pred_index_matlab=False):
    # [L20 - Passo 4] PCKh: distanza L2 / dimensione della testa <= soglia, solo visibilità >= 0
    kpnt_gt = torch.as_tensor(kpnt_gt, dtype=torch.float32)
    kpnt_pred = torch.as_tensor(kpnt_pred, dtype=torch.float32)
    visibility = torch.as_tensor(visibility)
    if gt_index_matlab:
        kpnt_gt = kpnt_gt - 1
    if pred_index_matlab:
        kpnt_pred = kpnt_pred - 1
    valid = visibility >= 0
    distances = torch.linalg.norm(kpnt_gt[:, :2] - kpnt_pred[:, :2], dim=1)
    correct = (distances / head_size) <= threshold
    return (correct & valid).int(), valid.int()


def compute_head_size(head_bbox, SC_BIAS=0.6):
    x1, y1, x2, y2 = head_bbox
    return np.linalg.norm([x2 - x1, y2 - y1]) * SC_BIAS


def compute_metrics(test_gt, predictions, pchk_threshold=0.1, iou_threshold=0.5,
                    score_threshold=0.5, gt_index_matlab=True, pred_index_matlab=False,
                    verbose=True):
    """Restituisce Recall@iou, PCKh media pesata e PCKh per giunto.

    Nota: il default di pchk_threshold qui è 0.1 (la soglia d'esame); nel notebook
    la funzione ha 0.5 come default ma viene chiamata con 0.1.
    """
    n_joints = len(KEYPOINT_NAMES)
    total_gt, total_tp = 0, 0
    total_correct = torch.zeros(n_joints)
    total_valid = torch.zeros(n_joints)

    for img_name in test_gt.keys():
        group = test_gt[img_name]
        pred = predictions[img_name]          # come nel notebook: ogni immagine DEVE esserci
        gt_keys, pred_keys = list(group.keys()), list(pred.keys())

        # [L20 - Passo 1] filtro sullo score
        scores = torch.tensor([pred[k]["scores"] for k in pred_keys])
        keep = scores >= score_threshold
        gt_boxes = torch.tensor([group[k]["bbox"] for k in gt_keys], dtype=torch.float32).reshape(-1, 4)
        pred_boxes = torch.tensor([pred[k]["bbox"] for k in pred_keys], dtype=torch.float32).reshape(-1, 4)
        pred_boxes = pred_boxes[keep]
        pred_keys = [k for k, valid in zip(pred_keys, keep.tolist()) if valid]

        matches = match_people(gt_boxes, pred_boxes, iou_threshold=iou_threshold)
        total_gt += len(gt_keys)
        total_tp += len(matches)
        matched_gt = dict(matches)

        for i, gt_key in enumerate(gt_keys):
            person_gt = group[gt_key]
            visibility = torch.as_tensor(person_gt["visibility"])
            if i not in matched_gt:
                # persona non trovata: i suoi keypoint validi contano come errori
                total_valid += (visibility >= 0).int()
                continue
            person_pred = pred[pred_keys[matched_gt[i]]]
            head_size = compute_head_size(person_gt["head_bbox"])
            correct, valid = compute_pckh(person_gt["keypoints"], person_pred["keypoints"],
                                          head_size, visibility, threshold=pchk_threshold,
                                          gt_index_matlab=gt_index_matlab,
                                          pred_index_matlab=pred_index_matlab)
            total_correct += correct
            total_valid += valid

    detection_recall = total_tp / total_gt if total_gt > 0 else 0
    pckh_per_joint = total_correct / total_valid.clamp(min=1)
    joint_counts = total_valid.clone()
    joint_counts[EVAL_EXCLUDED_JOINTS] = 0
    joint_ratio = joint_counts / joint_counts.sum().clamp(min=1)
    mean_pckh = torch.sum(pckh_per_joint * joint_ratio).item()

    if verbose:
        print(f"Detection Recall@{iou_threshold}: {detection_recall:.4f}")
        print(f"(Weighted-Avg) PCKh@{pchk_threshold}: {mean_pckh:.4f}")
    return {"detection_recall": detection_recall, "pckh_mean": mean_pckh,
            "pckh_per_joint": pckh_per_joint, "joint_ratio": joint_ratio}


def check_predictions(gt, predictions):
    """Controlli di formato prima della consegna (non sono nel notebook della docente)."""
    missing = [k for k in gt if k not in predictions]
    assert not missing, f"{len(missing)} immagini senza predizione, es. {missing[:3]}"
    for img, persons in predictions.items():
        for k, p in persons.items():
            assert len(p["bbox"]) == 4, (img, k)
            assert np.asarray(p["keypoints"]).shape == (len(KEYPOINT_NAMES), 2), (img, k)
            assert isinstance(p["scores"], float), (img, k)


def save_predictions(predictions, path):
    with open(path, "w") as f:
        json.dump(predictions, f)
