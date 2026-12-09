# uso: python src/plot_curves.py pose_v1
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import FIG_DIR, OUTPUT_DIR


def main(run="pose_v1"):
    log = pd.read_csv(OUTPUT_DIR / f"train_log_{run}.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    ax1.plot(log.epoca, log.train_loss, label="train")
    ax1.plot(log.epoca, log.val_loss, label="validation")
    ax1.set_xlabel("epoca")
    ax1.set_ylabel("MSE mascherata")
    ax1.legend()
    ax2.plot(log.epoca, log.pckh_val_box_veri, color="tab:green")
    ax2.set_xlabel("epoca")
    ax2.set_ylabel("PCKh@0.1 validation (box veri)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"curve_{run}.png", dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])
