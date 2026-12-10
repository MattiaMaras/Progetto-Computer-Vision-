import os
import random
from pathlib import Path

import numpy as np
import torch

# su colab: os.environ["CV_PROJECT_ROOT"] = "/content/drive/MyDrive/Progetto"
ROOT = Path(os.environ.get("CV_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
TRAIN_IMG_DIR = DATA_DIR / "train"
TEST_IMG_DIR = DATA_DIR / "test"
TRAIN_PKL = DATA_DIR / "train.pkl"
TEST_PKL = DATA_DIR / "test.pkl"
CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figure"

SEED = 0
CFG = {
    "val_size": 0.15,
    "det_cache_min_score": 0.05,
    "det_score_thresh": 0.5,
    "box_enlarge": 1.25,
    "input_size": 384,
    "heatmap_size": 96,
    "sigma": 3.0,
    "scale_aug": 0.25,
    "rot_aug": 30,
    "rot_prob": 0.6,
    "flip_prob": 0.5,
    "batch_size": 32,
    "init_ckpt": "pose_v3_best.pth",
    "lr": 1e-4,
    "epochs": 10,
    "lr_milestones": [7],
    "lr_gamma": 0.1,
    "patience": 5,
    "num_workers": 6,
    "subpixel": True,
    "flip_test": True,
}

KEYPOINT_NAMES = [
    "Right Ankle", "Right Knee", "Right Hip", "Left Hip", "Left Knee", "Left Ankle",
    "Pelvis", "Thorax", "Upper Neck", "Head Top",
    "Right Wrist", "Right Elbow", "Right Shoulder", "Left Shoulder", "Left Elbow", "Left Wrist",
]
N_KEYPOINTS = len(KEYPOINT_NAMES)

SKELETON = [(0, 1), (1, 2), (2, 6), (6, 3), (3, 4), (4, 5),
            (6, 7), (7, 8), (8, 9),
            (7, 12), (12, 11), (11, 10),
            (7, 13), (13, 14), (14, 15)]

FLIP_PAIRS = [(0, 5), (1, 4), (2, 3), (10, 15), (11, 14), (12, 13)]

EVAL_EXCLUDED_JOINTS = [6, 7]  # pelvis e thorax


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
