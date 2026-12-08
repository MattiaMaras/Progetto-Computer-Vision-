"""Configurazione unica del progetto: percorsi, costanti del dataset, iperparametri.

Tutti i percorsi passano da qui, così lo stesso codice gira sul Mac e su Colab.
Su Colab basta impostare, prima di importare questo modulo:
    import os; os.environ["CV_PROJECT_ROOT"] = "/content/drive/MyDrive/Progetto"
"""
import os
import random
from pathlib import Path

import numpy as np
import torch

# ============ PERCORSI ============
ROOT = Path(os.environ.get("CV_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = ROOT / "data"
TRAIN_IMG_DIR = DATA_DIR / "train"
TEST_IMG_DIR = DATA_DIR / "test"
TRAIN_PKL = DATA_DIR / "train.pkl"
TEST_PKL = DATA_DIR / "test.pkl"
CHECKPOINT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figure"

# ============ IPERPARAMETRI ============
SEED = 0
CFG = {
    "val_size": 0.15,   # frazione di VIDEO (gruppi) messa nel validation
}

# ============ COSTANTI DEL DATASET (slide "Dataset": l'ordine non va mai cambiato) ============
KEYPOINT_NAMES = [
    "Right Ankle", "Right Knee", "Right Hip", "Left Hip", "Left Knee", "Left Ankle",
    "Pelvis", "Thorax", "Upper Neck", "Head Top",
    "Right Wrist", "Right Elbow", "Right Shoulder", "Left Shoulder", "Left Elbow", "Left Wrist",
]
N_KEYPOINTS = len(KEYPOINT_NAMES)

SKELETON = [(0, 1), (1, 2), (2, 6), (6, 3), (3, 4), (4, 5),   # gambe e bacino
            (6, 7), (7, 8), (8, 9),                           # busto e testa
            (7, 12), (12, 11), (11, 10),                      # braccio destro
            (7, 13), (13, 14), (14, 15)]                      # braccio sinistro

# Coppie destra/sinistra da scambiare nel flip orizzontale
FLIP_PAIRS = [(0, 5), (1, 4), (2, 3), (10, 15), (11, 14), (12, 13)]

# Il notebook di valutazione esclude Pelvis e Thorax dalla media
EVAL_EXCLUDED_JOINTS = [6, 7]


def get_device():
    """cuda (Colab) -> mps (Mac M4) -> cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
